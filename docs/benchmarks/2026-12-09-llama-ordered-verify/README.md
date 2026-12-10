# Projections ordonnées pour la vérification spéculative Llama

Essai sur RTX 4080 SUPER et Llama 3.2 1B Instruct Q4_K_M, dans la suite du [test du prompt lookup indexé](../2026-12-09-llama-indexed-lookup/README.md). L'option `RBITNET_CUDA_VERIFY_ORDERED=1` réutilise le noyau `ordered_warp_gemm` pour les projections des couches pendant la vérification de plusieurs positions avec un KV F32. Elle s'applique aux chemins glouton et logits. Le préremplissage, la tête de sortie et le décodage sériel conservent leurs noyaux actuels.

## Résultats

Latence totale médiane en millisecondes, hors chauffe.

| Requête | Sériel | Lookup 8 | Lookup 15 | Lookup 15 ordonné | Indexé | Indexé ordonné |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Édition Python | 795,51 | 800,99 | 802,15 | 798,24 | 825,90 | 790,67 |
| Édition Rust | 744,25 | 758,14 | 755,64 | 751,43 | 757,21 | 744,03 |
| Conversion JSON | 343,09 | 376,85 | 355,84 | 333,71 | 362,88 | 338,44 |
| Récit libre | 851,34 | 872,52 | 869,50 | 859,64 | 862,47 | 845,94 |

Pour l'édition Python, l'indexé accepte toujours 11 propositions en trois blocs. Le temps moyen de vérification par bloc tombe de **22,99 à 10,45 ms**. Le gain total par rapport au sériel est d'environ **0,6 %**. Pour l'édition Rust, la vérification moyenne tombe de 22,35 à 7,19 ms, avec trois propositions acceptées en deux blocs dans la variante ordonnée et un temps total proche du sériel. Le seuil de **10 %** sur les deux éditions reste hors d'atteinte pour ce corpus. L'option reste expérimentale et désactivée par défaut.

Les 192 requêtes mesurées et les 48 requêtes de chauffe produisent les mêmes IDs, textes et motifs d'arrêt que leur référence sérielle. La conversion contient les six enregistrements sous forme de JSON Lines, alors que le prompt demande un tableau. Les [mesures brutes](measurements.jsonl) contiennent les prompts, une réponse et sa séquence d’IDs de référence par scénario, les métriques par passage et les empreintes des fichiers. Les latences du premier fragment sont stables à l'échelle de ces mesures.

## Protocole

- Même binaire Rust, même DLL CUDA `sm_89`, même GGUF et même tokenizer pour les six variantes. Le cache de préfixes est désactivé et la température est à zéro.
- Deux contextes CUDA partagent les mêmes poids résidents. Chacun capture ses graphes de vérification. La configuration du noyau intervient avant la création du premier bloc.
- Les cas Python, JSON et récit libre reprennent les prompts du premier essai. Un renommage dans un module Rust ajoute un second cas d'édition. Deux passages de chauffe par variante précèdent huit répétitions mesurées. L'ordre des variantes tourne à chaque passage.
- Les temps sont mesurés dans le runtime de streaming, hors transport HTTP. La mesure du premier fragment démarre avec la requête. Le GPU est partagé avec le bureau.
- L'oracle CUDA a comparé logits, argmax et reprise après rollback à la référence sérielle pour 1, 2, 7, 15 et 16 positions. Une capture Nsight distincte a observé les noyaux `ordered_warp_gemm` dans les graphes de vérification.

## Reproduction

Utiliser le modèle, le tokenizer et la configuration du [premier essai](../2026-12-09-llama-indexed-lookup/README.md#reproduction), avec une DLL reconstruite par `scripts/build_cuda_quant.ps1` et l'ablation étendue.

```powershell
$env:RBITNET_TEST_ORDERED_VERIFY_ABLATION = '1'
cargo test --locked --release -p bitnet-core --lib measure_speculative_lookup_on_cuda -- --ignored --nocapture --test-threads=1
```
