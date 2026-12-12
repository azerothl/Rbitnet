# GPT-OSS 20B sur RTX 4080 SUPER, calcul CUDA par tuiles

Le profil expérimental traite un prompt de 512 tokens en **431,5 ms** et génère **164,5 tokens/s**. Par rapport aux optimisations de réutilisation précédentes, le préremplissage prend 39,9 % de temps en moins, la génération gagne 29,7 % et le temps de réponse HTTP baisse de 32,3 %. Sur ce test, Rbitnet atteint 86 % du débit de génération de llama.cpp et 76 % de celui d’Ollama. Le préremplissage reste 6,5 fois plus long que celui de llama.cpp.

| Configuration | Requêtes mesurées | Préremplissage médian | Génération médiane | HTTP médian |
|---|---:|---:|---:|---:|
| Rbitnet, réutilisation précédente, blocs de 32 | 6 | 718,0 ms | 126,9 tok/s | 1 229,1 ms |
| Rbitnet, tuiles, blocs de 128 | 3 | 472,0 ms | 164,5 tok/s | 887,6 ms |
| Rbitnet, tuiles, blocs de 256 | 3 | 446,0 ms | 164,5 tok/s | 842,6 ms |
| **Rbitnet, tuiles, bloc de 512** | **6** | **431,5 ms** | **164,5 tok/s** | **831,7 ms** |
| llama.cpp b13001 | 3 | 66,0 ms | 191,3 tok/s | 426,6 ms |
| Ollama 0.40.22 | 3 | 68,1 ms | 216,1 tok/s | 399,6 ms |

Les deux séries de trois requêtes à 512 tokens donnent respectivement 432 et 430 ms en préremplissage, 164,5 et 164,1 tok/s en génération. Les médianes du tableau portent sur l’ensemble des observations de chaque mode. Le pic global de mémoire GPU relevé est de 13 465 Mio pour les blocs de 512 et de 13 334 Mio pour le témoin. Il inclut les autres applications.

## Protocole et limites

- Windows, RTX 4080 SUPER 16 Go, compilation locale SM89, contexte de 2 048, une requête à la fois, 512 tokens d’entrée et 64 tokens générés à température zéro. Même GPT-OSS 20B Q4_K_M de 11 624 759 488 octets, experts MXFP4. Le serveur llama.cpp ouvre le même fichier que Rbitnet. Le journal d’Ollama identifie le blob `c27536640e410032865dc68781d80a08b98f8db5e93575919af8ccc0568aeb4f` du [contrôle de poids précédent](../2026-12-12-shared-cuda/hashes.json). [Empreintes des sources et binaires](hashes.json).
- Le témoin utilise la même DLL finale avec les deux réutilisations précédentes, les blocs de 32 et la nouvelle option à zéro. Les blocs de 512 et le témoin sont testés deux fois, dans des ordres inversés. Les blocs intermédiaires sont testés entre les deux séries. Une chauffe par lancement est exclue. Les [mesures brutes](measurements.csv) incluent les chauffes et les empreintes des textes. Les lignes `before_router_staging` isolent l’étape intermédiaire décrite ci-dessous.
- Rbitnet désactive les préfixes. Les compteurs confirment 575 tokens traités et respectivement 16, 4, 2 et 1 blocs de préremplissage. Le script vérifie les identifiants des tokens de llama.cpp et l’absence de cache de prompt. Ollama utilise le texte brut, un rechargement et une entrée d’amorçage distincte hors chronométrage. Les 512 tokens sont recalculés. Rbitnet et llama.cpp utilisent un cache K/V F32, Ollama un cache F16.
- Le débit reprend la convention du [banc d’essai](../../../scripts/benchmark_engines.py), soit 64 tokens divisés par la durée de génération signalée par chaque moteur. Les frontières temporelles des API peuvent différer. Le temps HTTP est celui de la requête complète, modèle chargé. Les moteurs ont tourné successivement avec une activité CPU de fond variable. Les références concurrentes ont été mesurées dans la série précédente, juste avant le dernier changement interne du routeur. Le faible nombre de répétitions limite la précision des écarts modestes. Ces chiffres ne comparent pas la qualité respective des moteurs.

## Où passe le temps

Deux captures Nsight Systems d’une requête de même longueur séparent le préremplissage de la génération après le premier argmax complet. Entre [le calcul direct](ordered.json) et [le chargement coopératif](staged.json), les 1 512 projections du routeur sur les 63 pas de génération passent de **69,38 à 10,50 ms** de temps GPU cumulé. La génération HTTP passe de 141,4 à 164,5 tok/s. Les sommes CUDA et les chronomètres HTTP sont des mesures distinctes.

Sur 430,25 ms de calcul GPU en préremplissage, les projections gate et up fusionnées occupent 189,83 ms, down 99,86 ms, Q5_0 68,41 ms et Q4_K 31,76 ms. Les experts représentent donc 67 % du calcul. Diviser leur seul coût par deux laisserait encore environ 285 ms. Pour viser 200 ms, il faudra aussi accélérer les projections denses ou réduire davantage le coût des experts.

## Ce qui change

Dans le moteur CUDA, `RBITNET_CUDA_ORDERED_TILE=1` active les optimisations de cette série et les deux chemins de réutilisation précédents. La variable est lue une fois par processus. Elle ne modifie ni les poids GGUF ni la précision des activations.

- Les [experts MXFP4](../../../native/cuda_quant/src/moe_mxfp4_tile.cuh) utilisent un groupe de 32 threads pour traiter huit affectations. Les projections gate et up partagent leurs lectures des activations et appliquent directement les biais et l’activation. La projection down calcule deux lignes à la fois. Les réductions suivent les mêmes ordres de multiplication, d’addition et de sélection qu’en série. Les petits lots, les banques dynamiques et les formats mixtes gardent leur chemin dédié.
- Les [projections ordonnées](../../../native/cuda_quant/src/ordered_gemm.cuh) admissibles traitent quatre lignes et quatre tokens pour Q5_0 et huit tokens par ligne pour Q4_K. Le code est partagé entre les appels qui passent par ces projections. Ce test ne permet pas de chiffrer un gain sur Qwen4, Llama, MLA ou le CPU.
- En génération, [GPT-OSS](../../../native/cuda_quant/src/gpt_full.cuh) calcule Q, K, V et leurs biais en un seul lancement lorsque Q et K sont en Q5_0 et V en Q5_0 ou Q8_0. Le routeur garde les accumulateurs ordonnés et départage les égalités sur le plus petit numéro d’expert. Pour 32 experts, un groupe de 32 threads fait la sélection. À un token, les opérandes du routeur F32 sont chargés en mémoire partagée jusqu’à une largeur de 4 096.
- Le [préremplissage intégral](../../../native/cuda_quant/src/gpt_prefill.cuh) accepte jusqu’à 512 tokens. Le [code Rust](../../../crates/bitnet-core/src/native/gpt_full.rs) essaie des capacités décroissantes en cas de refus avant le premier token. Le cache de graphes garde les tailles de 1 à 32 et un emplacement pour le bloc complet. Les autres fins de prompt passent en exécution directe. Au-delà de 32, la vérification à toutes les positions réserve sa mémoire de sortie à la demande. Pour un prompt de 512 tokens et un vocabulaire de 201 088, le serveur qui ne demande que les derniers logits évite ainsi de réserver 392,75 Mio. Le chemin segmenté garde sa limite de 32.

## Vérification numérique

Le [test sur modèle réel](../../../crates/bitnet-core/src/native/gpt_norm_runtime_tests.rs) donne le même token en entrée à chaque étape des deux calculs. Il compare le vocabulaire entier après 32, 127, 128, 255, 256, 511 et 512 tokens, puis pendant trois pas de génération forcée, sur un texte français et un extrait de Rust. Les 4 021 760 logits sont finis et identiques bit à bit, y compris face aux 20 vecteurs enregistrés avec la bibliothèque précédente. Les textes HTTP des variantes Rbitnet concordent pour chaque entrée. Les [tests du routeur](../../../crates/bitnet-core/src/native/gpt_full.rs) couvrent les ex æquo, les zéros signés et les NaN. Le [test CUDA des blocs](../../../crates/bitnet-core/src/native/gpt_block_tests.rs) contrôle aussi les sorties sur toutes les positions et la restauration du préfixe.

La suite Rust `bitnet-core` en release donne 272 tests réussis et 6 ignorés. Les contrôles CUDA ciblés ont ensuite été lancés explicitement. Les cinq configurations de la suite GPT-OSS existante passent aussi les contrôles de graine, de pénalités, de préfixe et d’annulation. Leurs 24 sorties de référence et le fichier de réponses correspondent aux 25 fichiers témoins antérieurs.

Une expérience séparée a quantifié les activations de gate et up par blocs de 32 sur le GPU puis utilisé les Tensor Cores entiers avec les poids MXFP4. Les 128 résultats d’une tuile de référence exactement représentable concordent. Sur le modèle réel, l’arrondi change 3 619 582 logits sur 4 021 760, à 18 positions sur 20. Le top 1 reste identique mais la divergence KL maximale atteint 0,04943 et l’erreur maximale divisée par `1 + |référence|` atteint 3,148. Les deux positions à 32 tokens gardent le chemin initial. Cette variante a été retirée avant chronométrage.

## Activation sur un serveur GPT-OSS déjà configuré en résidence complète CUDA

```powershell
$env:RBITNET_CUDA_ORDERED_TILE = '1'
$env:RBITNET_CUDA_GPT_PREFILL = '1'
$env:RBITNET_CUDA_GPT_PREFILL_TOKENS = '512'
$env:RBITNET_CUDA_GPT_PREFILL_TILE = '0'
```

Redémarrer le serveur avec la nouvelle DLL. Pour retrouver le témoin, remettre `RBITNET_CUDA_ORDERED_TILE` à zéro, les blocs à 32 et activer `RBITNET_CUDA_MOE_REUSE` et `RBITNET_CUDA_ORDERED_REUSE`. Le nouveau profil est expérimental et désactivé par défaut. Le déroulage de la boucle de normalisation ordonnée et la gestion du tampon de regroupement sont communs aux deux profils.

## Reproduction

Utiliser le [protocole commun](../2026-12-12-shared-cuda/README.md) et le [script de comparaison](../2026-12-12-shared-cuda/compare.py) depuis la racine du dépôt. Les variables de chemin ci-dessous désignent les fichiers de ce protocole. Le chemin `$ancienneDll` désigne la DLL antérieure aux nouvelles optimisations. La bibliothèque mesurée est compilée pour SM89. Le script de compilation par défaut cible plusieurs architectures.

```powershell
cargo build --locked --release -p bitnet-server --bin rbitnet-server
./scripts/build_cuda_quant.ps1
$dll = (Resolve-Path native/cuda_quant/build/rbitnet_cuda_quant64.dll).Path
$env:RBITNET_CUDA_DEVICE_BUDGET_MB = '12288'
$env:RBITNET_CUDA_DEVICE_MARGIN_MB = '256'
$env:RBITNET_GPT_WIDE_TEST = '1'
$env:RBITNET_GPT_BLOCK_GGUF = $gguf
$env:RBITNET_GPT_BLOCK_TOKENIZER = $tokenizer
$env:RBITNET_CUDA_QUANT_LIB = $ancienneDll
$env:RBITNET_GPT_WIDE_EXPECT = '32'
$env:RBITNET_GPT_WIDE_SAVE = 'target/ordered-reference'
$env:RBITNET_CUDA_MOE_REUSE = '1'
$env:RBITNET_CUDA_ORDERED_REUSE = '1'
cargo test --locked --release -p bitnet-core --lib actual_gpt_wide_blocks -- --nocapture --test-threads=1
if ($LASTEXITCODE) { throw 'Échec de la référence' }
$env:RBITNET_GPT_WIDE_REFERENCE = $env:RBITNET_GPT_WIDE_SAVE
Remove-Item Env:RBITNET_GPT_WIDE_SAVE
$env:RBITNET_GPT_WIDE_EXPECT = '512'
$env:RBITNET_CUDA_QUANT_LIB = $dll
$env:RBITNET_CUDA_MOE_REUSE = '0'
$env:RBITNET_CUDA_ORDERED_REUSE = '0'
$env:RBITNET_CUDA_ORDERED_TILE = '1'
cargo test --locked --release -p bitnet-core --lib actual_gpt_wide_blocks -- --nocapture --test-threads=1
if ($LASTEXITCODE) { throw 'Échec de la comparaison des logits' }
python docs/benchmarks/2026-12-12-shared-cuda/compare.py --gguf $gguf --tokenizer $tokenizer --dll $dll --llama $llamaServer --ollama-models $ollamaModels --prime --out target/ordered-run --modes tile512 combined tile128 tile256 combined tile512 llama.cpp ollama
```

Sans ancienne DLL, le second test peut aussi comparer les blocs au calcul série de la DLL courante en laissant `RBITNET_GPT_WIDE_REFERENCE` et `RBITNET_GPT_WIDE_SAVE` non définies.
