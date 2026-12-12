# Préremplissage CUDA commun et comparaison des moteurs

## GPT-OSS 20B sur RTX 4080 SUPER

Rbitnet traite le prompt de 512 tokens en **741 ms** au lieu de **1 666,5 ms** avec les deux options activées. Le débit de préremplissage passe de 307 à 691 tokens/s. Le temps HTTP baisse de 43,1 % et le débit de génération augmente de 6,6 %. La requête complète prend encore 2,93 fois le temps de llama.cpp.

| Configuration | Mesures | Préremplissage médian | Génération médiane (tok/s) | HTTP médian |
|---|---:|---:|---:|---:|
| Rbitnet, blocs de 32 existants | 6 | 1 666,5 ms | 114,3 | 2 236,7 ms |
| Rbitnet, réutilisation des poids des experts | 3 | 1 118,0 ms | 114,7 | 1 682,5 ms |
| Rbitnet, experts et projections denses | 6 | 741,0 ms | 121,8 | 1 272,2 ms |
| llama.cpp b13001 | 6 | 70,5 ms | 182,7 | 434,0 ms |
| Ollama 0.40.21 avec amorçage | 3 | 72,3 ms | 203,1 | 415,4 ms |

Les [échantillons](samples.csv) incluent les chauffes et la série exclue. Les [médianes](medians.json) regroupent les observations retenues. Les [empreintes SHA-256](hashes.json) identifient les poids, le tokenizer, les binaires et les trois sources CUDA concernées. Les comparaisons entre moteurs décrivent ces configurations précises. Elles ne mesurent pas la qualité relative des réponses.

### Conditions et contrôles

- Windows, RTX 4080 SUPER 16 Go, pilote 610.88, CUDA 13.3. Compilation locale SM89 du travail en cours sur `codex/qwen4-native`, base `d1ad7dba9140c7273cc7834379474f7c0e1ade7b` avec les modifications Qwen4 déjà présentes. Le code de réutilisation des lignes dépend de `quant_row_dots` dans ce même arbre.
- Même fichier GPT-OSS 20B Q4_K_M, SHA-256 vérifié séparément sur le GGUF et le blob Ollama. Les matrices des experts sont en MXFP4. Un client, contexte 2 048, 512 tokens en entrée, 64 en sortie, température zéro. Trois variantes d’un même prompt narratif, une chauffe exclue à chaque démarrage. Le débit affiché est 64 divisé par la durée de décodage de chaque API en secondes, selon `scripts/benchmark_engines.py`. Les frontières temporelles peuvent varier selon le moteur.
- Rbitnet et llama.cpp utilisent un cache K/V F32. Ollama utilise F16, confirmé dans son journal. Identifiants du tokenizer vérifiés avec llama.cpp et transmis à `/completion`. Rbitnet traite le texte brut avec le tokenizer officiel. Ollama reçoit ce texte avec `raw=true`. Les comptes d’entrée et sortie ont été contrôlés pour chaque requête.
- Rbitnet désactive les préfixes et enregistre 16 blocs et 575 tokens du moteur résident par requête. llama.cpp désactive `cache_prompt` et confirme `timings.cache_n=0`. Ollama recharge le modèle en dehors du chronométrage puis traite une autre entrée de 512 tokens dont le premier token diffère. L’API confirme zéro token réutilisé. Sans cet amorçage après rechargement, Ollama mesurait 286,2 ms de préremplissage. Cette série reste séparée.
- La première série témoin de `ab3` a coïncidé avec une compilation externe et une utilisation GPU de 2 à 3 % en fin de requête. La série entière est marquée `excluded_contention` et remplacée par `ab4`. L’ordre retenu pour Rbitnet est deux options, experts seuls, deux options, témoin et témoin de remplacement. Les références ont tourné séparément, dans les deux ordres. Le faible nombre de mesures et la charge variable de la machine limitent la précision des petits écarts de décodage.
- Le test réel compare deux corpus de 160 tokens, 12 positions par corpus, en série et sous cinq configurations. Les 144 vecteurs de logits complets, dont 24 références et 120 observations, et le fichier de réponses ont les mêmes empreintes avec les deux options désactivées puis activées. Les tests de préfixe, pénalités, graine et annulation passent. Les textes HTTP correspondent entre variantes Rbitnet pour chaque entrée. La suite `bitnet-core` en release donne 271 réussites et six tests ignorés. Les contrôles CUDA facultatifs ont été lancés séparément.

## Portée des deux options

`RBITNET_CUDA_MOE_REUSE=1` construit en parallèle la liste des affectations sur les banques fixes de GPT-OSS et MLA. Un groupe de threads décompresse une ligne une fois pour un maximum de quatre affectations. Le routage, la sélection des biais, l’ordre des multiplications et additions et la réduction finale par emplacement sont conservés. Les blocs d’un token et les tuiles MXFP4 explicitement demandées conservent leur chemin existant. Les experts dynamiques et les experts de Qwen4 gardent leurs propres chemins.

`RBITNET_CUDA_ORDERED_REUSE=1` réutilise les lignes de poids par quatre tokens pour les projections ordonnées admissibles à partir de 512 lignes. Le calcul matrice-vecteur commun lit aussi plus efficacement les blocs Q4_0 et Q5_0 alignés. GPT-OSS et MLA empruntent le chemin ordonné. Les chemins ordonnés de Llama et Qwen peuvent en bénéficier selon la configuration. Les projections SIMT et TF32 habituelles gardent leur sélection. Les deux options sont expérimentales et désactivées par défaut. Redémarrer le processus après tout changement.

### Attribution des coûts

Les traces Nsight comparent une requête avec les experts optimisés à une requête avec les deux options. La séparation se fait après la deuxième réduction argmax qui produit le premier token. Chaque capture contient 1 152 projections groupées pendant le préremplissage et 4 536 projections d’experts sur les 63 pas de génération suivants. Les sommes de temps GPU sont distinctes des latences HTTP.

| Somme des temps CUDA | [Experts seuls](gpt-profile.json) | [Deux options](optimized-profile.json) |
|---|---:|---:|
| Préremplissage, matrices des experts MXFP4 | 512,3 ms | 511,7 ms |
| Préremplissage, projections Q5_0 | 421,6 ms | 102,1 ms |
| Préremplissage, projections Q4_K | 79,7 ms | 37,7 ms |
| Préremplissage, ensemble des kernels | 1 094,2 ms | 730,6 ms |
| Décodage, projections Q5_0 | 124,6 ms | 101,0 ms |
| Décodage, ensemble des kernels | 547,3 ms | 512,7 ms |

Les [mesures isolées de GPT-OSS](kernel.json) utilisent les poids et biais réels de la couche 0 et des entrées synthétiques. À 32 tokens avec quatre experts tirés aléatoirement sans remise, le FFN passe de 2,588 à 1,574 ms. Les [projections denses](dense.json) proviennent des couches 1 et 12. Les temps des petites matrices sont plus variables, en particulier en génération.

Sur [deux couches réelles de GLM-4.7 Flash Q4_K_M](glm.json), avec des activations et des affectations synthétiques, le FFN routé de 32 tokens passe de 1,278 à 0,681 ms pour la couche 1 et de 1,078 à 0,650 ms pour la couche 20. Les sorties sont identiques bit à bit. Ces mesures CUDA isolées excluent les transferts et utilisent trois séries par mode de 16 répétitions sous graphe. Le modèle GLM complet n’a pas été chronométré. Aucun gain chiffré n’est extrapolé à Llama, Qwen ou au CPU.

## Priorités pour le moteur natif

1. **Partager un calcul matriciel quantifié entre les familles.** Le [sélecteur CUDA de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu) choisit entre calcul matrice-vecteur, petits lots et calcul matriciel selon les types, la carte, le lot et les experts. Son [implémentation MMQ](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmq.cu) prépare les activations quantifiées pour plusieurs lignes de poids et gère des affectations d’experts. Pour Rbitnet, tester d’abord le réemploi des activations sur les projections gate et up des experts MXFP4, puis sur Q4_K et Q6_K. Mesurer le coût de préparation, le calcul et la réduction ensemble. Une quantification des activations peut modifier les logits et nécessite une validation distincte. Les liens décrivent le code amont consulté, la référence chronométrée est b13001.
2. **Choisir le kernel selon la taille de chaque groupe d’expert.** Les matrices des experts représentent 70 % du temps GPU de préremplissage optimisé. Même en éliminant ce coût, il resterait près de 219 ms de calcul dans cette trace. Évaluer les petits groupes avec le chemin exact et les groupes plus fournis avec des tuiles matricielles. Tester ensuite des blocs supérieurs à 32 tokens, avec une limite de mémoire et un repli avant modification de l’état.
3. **Traiter le décodage séparément.** Les experts MXFP4, les projections Q5_0 et le routeur ordonné consomment environ 138, 101 et 76 ms sur les 63 pas. Tester d’abord la réutilisation des entrées gate/up en gardant les biais et le clamp GPT-OSS. Contrôler les identifiants sélectionnés et les logits après chaque changement. Le [code de fusion matrice-vecteur](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmvq.cu) donne des exemples de spécialisation.
4. **Distinguer calcul, mémoire et service.** [Ollama 0.40.21](https://github.com/ollama/ollama/blob/v0.40.21/llm/server.go) lance llama-server pour les GGUF, ce que confirme le journal de ce test. Sa [politique de placement](https://docs.ollama.com/faq) privilégie une carte quand le modèle y tient. Pour plusieurs requêtes simultanées, [vLLM](https://docs.vllm.ai/en/latest/configuration/optimization/) donne la priorité aux pas de génération et remplit le reste du budget avec des morceaux de prompts. Mesurer cette politique avec plusieurs clients et le délai entre tokens. Elle ne résout pas la latence des projections observée ici avec un seul client.

## Reproduction locale

Renseigner les chemins locaux `$gguf`, `$tokenizer`, `$llamaServer` et `$ollamaModels` avant l’exécution. Le [script de comparaison](compare.py) s’exécute depuis la racine du dépôt sous Windows avec Python, `tokenizers`, `requests` et `psutil`. Il utilise un serveur local par moteur, des ports libres et le modèle Ollama local `rbitnet-bench-gpt-oss-20b:q4_k_m`. Le contrôle de VRAM cible une carte de 16 Go. Le script consolidé inclut les contrôles de charge et de cohérence ajoutés au fil des essais. Choisir un répertoire de sortie neuf.

```powershell
cargo build --locked --release -p bitnet-server --bin rbitnet-server
./scripts/build_cuda_quant.ps1
$env:RBITNET_CUDA_QUANT_LIB = (Resolve-Path native/cuda_quant/build/rbitnet_cuda_quant64.dll).Path
$env:RBITNET_CUDA_DEVICE_BUDGET_MB = '12288'
$env:RBITNET_CUDA_DEVICE_MARGIN_MB = '256'
$env:RBITNET_CUDA_QUANT_SMOKE = '1'
$env:RBITNET_CUDA_GROUPED_MOE_TEST = '1'
$env:RBITNET_GPT_BLOCK_RUNTIME_TEST = '1'
$env:RBITNET_GPT_BLOCK_GGUF = $gguf
$env:RBITNET_GPT_BLOCK_TOKENIZER = $tokenizer
foreach ($mode in '0','1') {
    $env:RBITNET_CUDA_MOE_REUSE = $mode
    $env:RBITNET_CUDA_ORDERED_REUSE = $mode
    $env:RBITNET_GPT_FASTPATH_OUTPUT_DIR = "target/shared-cuda-logits-$mode"
    cargo test --release -p bitnet-core --lib actual_gpt_ordered_fastpaths_cross_library -- --nocapture --test-threads=1
    if ($LASTEXITCODE) { throw "Échec de la validation des logits" }
}
$control = Get-ChildItem target/shared-cuda-logits-0 -File
if ($control.Count -ne 145) { throw "Références incomplètes" }
foreach ($file in $control) {
    $other = Join-Path target/shared-cuda-logits-1 $file.Name
    if ((Get-FileHash $file.FullName).Hash -ne (Get-FileHash $other).Hash) { throw $file.Name }
}
python docs/benchmarks/2026-12-12-shared-cuda/compare.py --gguf $gguf --tokenizer $tokenizer --dll $env:RBITNET_CUDA_QUANT_LIB --llama $llamaServer --ollama-models $ollamaModels --prime --out target/shared-cuda-run
```

Le script CUDA du dépôt construit plusieurs architectures. La DLL mesurée a été compilée avec sa seule cible SM89. Les microtests facultatifs se sélectionnent par les filtres `opt_in_ordered_gemm`, `optional_grouped_moe_exact`, `gpt_block_all_positions` et `mla_block_prefill_matches`.
