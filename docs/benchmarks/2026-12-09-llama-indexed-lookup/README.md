# Décodage spéculatif Llama avec un index de continuations

Essai sur RTX 4080 SUPER 16 Gio et Llama 3.2 1B Instruct Q4_K_M. Le prototype reprend deux idées du [rapport qwen4_fast](https://github.com/chenwainuo/qwen4_fast/blob/main/BENCHMARK_REPORT.md), plusieurs occurrences pour un même 4-gramme et l'augmentation de la taille des blocs selon les acceptations. Le vérificateur CUDA de Rbitnet conserve sa limite de 16 positions, dont une pour le token courant.

## Résultats

Latences médianes en millisecondes. Chaque cellule donne le temps au premier fragment puis le temps total. Les deux passages de chauffe sont exclus.

| Requête | Standard | Prompt lookup 8 | Prompt lookup 15 | Index adaptatif |
| --- | ---: | ---: | ---: | ---: |
| Édition Python, 220 tokens | 204,9 / 790,1 | 204,8 / 799,4 | 205,0 / 796,5 | 204,7 / 821,5 |
| Conversion JSON, 97 tokens | 101,8 / 339,4 | 102,0 / 375,6 | 101,8 / 351,9 | 101,7 / 359,7 |
| Récit libre, 314 tokens | 53,8 / 839,9 | 53,9 / 862,6 | 53,8 / 865,5 | 53,7 / 858,1 |

Les 96 requêtes mesurées et les 24 requêtes de chauffe produisent les mêmes IDs que la référence standard de leur scénario. Le renommage Python produit l'AST attendu après retrait des balises Markdown. La conversion contient les six enregistrements exacts en JSON Lines, alors que le prompt demande un tableau JSON. Cette différence de format apparaît dans tous les modes.

Sur l'édition, l'index adaptatif vérifie des blocs de 4, 8 et 15 propositions. Il en accepte 11 sur 27, soit 3,67 en moyenne par bloc. La vérification prend 22,84 ms par bloc en moyenne et la recherche 12 µs, d'après les compteurs. Le pas standard coûte environ 2,7 ms par token pendant le décodage. Il faudrait donc accepter environ huit propositions par bloc pour amortir une vérification à ce coût. Le gain de couverture de l'index ne compense pas ce coût sur ce modèle. Le prototype reste opt-in.

Les [mesures brutes](measurements.jsonl) contiennent le manifeste, les prompts, les latences, les compteurs, les textes et les listes d'IDs. La charge GPU avant le démarrage du test était de 26 % et 4 244 Mio étaient utilisés. Les lectures effectuées pendant les passages incluent l'activité du banc d'essai.

## Protocole

- Même runtime CUDA résident, même GGUF et même bibliothèque native pour les quatre modes. Préremplissage CUDA actif, réutilisation de préfixe désactivée et température 0.
- Comparaison du décodage standard, du prompt lookup actuel à 8 propositions (valeur par défaut), du prompt lookup actuel à 15 et de la variante indexée plafonnée à 15. La variante essaie 4, puis 8 et 15 si au moins 75 % du bloc précédent concorde. Le vérificateur du modèle cible décide de tous les tokens émis.
- Trois requêtes, une réédition de module Python, une conversion de lignes CSV en JSON et un récit libre. Deux passages de chauffe par mode et huit répétitions mesurées ensuite. L'ordre des modes alterne à chaque passage.
- Le temps au premier token est mesuré au premier fragment de texte émis par le runtime. Le temps total se termine au retour de la génération en streaming. Le test capture les vrais IDs générés, les sorties et les compteurs d'acceptation.
- La mesure utilise le moteur natif en streaming dans un seul processus. Elle exclut le transport HTTP et utilise un GPU partagé avec le bureau. Le manifeste enregistre la charge initiale et les empreintes des fichiers utilisés.

## Reproduction

Depuis un terminal avec MSVC actif, définir les chemins du GGUF, de son tokenizer et d'une DLL CUDA qui expose `llama_verify` et `llama_truncate`.

```powershell
$env:RBITNET_TEST_GGUF = '<llama-3.2-1b-instruct-q4_k_m.gguf>'
$env:RBITNET_TOKENIZER = '<tokenizer.json>'
$env:RBITNET_CUDA_QUANT_LIB = '<rbitnet_cuda_quant64.dll>'
$env:RBITNET_CUDA_PREFILL = '1'
$env:RBITNET_CUDA_RESIDENT = '1'
$env:RBITNET_PREFIX_KV = '0'
$env:RBITNET_SPECULATIVE_ADAPTIVE = '1'
$env:RAYON_NUM_THREADS = '16'
cargo test --locked --release -p bitnet-core --lib measure_speculative_lookup_on_cuda -- --ignored --nocapture --test-threads=1
```

Pour activer le prototype dans le serveur, combiner `RBITNET_SPECULATIVE_PLD=1` et `RBITNET_SPECULATIVE_INDEXED=1`. `RBITNET_SPECULATIVE_TOKENS=15` permet d'explorer toute la plage mesurée.
