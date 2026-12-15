# Qwen3-0.6B CPU : arrêt de tour et préremplissage Q8_0

Comparaison appariée de Rbitnet `b0dbfb06e0d1d2b9f6243fcf6ff96b0b7856767e`
et du candidat `bef2c7f5451bb5929bcbe3b3e0111e802ea5ffdf`, sur le même Ryzen 7
9800X3D (Windows x64, AVX-512, 4 threads). Il s'agit de deux versions de
Rbitnet, pas d'un classement entre machines ou moteurs différents.

| 4 questions × 4 répétitions | main | candidat |
|---|---:|---:|
| Textes identiques à la référence | 8/16 | 16/16 |
| Tokens en entrée | 932 | 932 |
| Tokens produits | 512 | 396 |
| Passes de décodage | 512 | 388 |
| Préremplissage, tokens/s | 114,38 | 177,52 |
| Tokens produits / temps de décodage, par seconde | 44,70 | 47,60 |
| Passes réelles de décodage/s | 44,70 | 46,63 |
| Temps HTTP moyen hors démarrage, ms | 1 242 | 864 |
| Temps HTTP médian, ms | 1 216 | 969 |
| Tokens du préfixe attendu / temps HTTP, par seconde | 19,92 | 28,65 |

Le temps HTTP total baisse de **30,5 %**, avec un gain sur les 16 paires. Le
débit de lecture du prompt augmente de 55,2 %. La différence de débit de
génération est plus petite et les longueurs changent : ce test court ne
mesure pas à lui seul un gain à nombre de tokens égal.

Sur la question de la capitale, la distribution choisit `<|im_end|>` au
huitième tirage, mais le vocabulaire contient également le texte ordinaire
`</s>`. Le code initial ne considérait que le premier identifiant candidat.
Le correctif arrête le calcul à 7 tokens utiles au lieu de 32, sans coupe
HTTP ni filtre sur les mots : 1 185 → 458 ms en moyenne. Le palindrome
s'arrête à 28 tokens. Les deux autres réponses gardent la limite de 32.
Les [deux fins de génération du modèle](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/generation_config.json)
sont reconnues par leurs balises spéciales, sans identifiant codé en dur.

## Contrôle à longueur constante

Prompt Pygame de la [démonstration](https://x.com/bebuu_ai/status/2132468148234240458),
avec le gabarit sans raisonnement de p0 (58 tokens d'entrée), 4 paires,
512 tokens produits par essai. Les 8 empreintes de texte sont identiques ;
le code demeure tronqué à cette limite. Le débit agrégé de génération passe
de 38,23 à 39,27 tokens/s et le temps HTTP médian de 13,23 à 13,12 s.
La dernière paire est sensiblement plus lente sur les deux versions.
Avec 4 paires seulement et une charge fluctuante, cette mesure ne suffit
pas pour conclure à un gain robuste en décodage long.

## Protocole et vérification

- [Entrées p0 à p3 et identifiants](https://github.com/bebuu-998/qwen-native/tree/ce0214f16deff5eb6283b1edd25f9423c3daa486/benchmarks/prompts)
  vérifiés exactement avec le tokenizer officiel. Textes et longueurs
  comparés aux deux variantes du [CSV public, limite 32](https://github.com/bebuu-998/qwen-native/blob/ce0214f16deff5eb6283b1edd25f9423c3daa486/benchmarks/results/q8-comparison.csv),
  en normalisant uniquement les fins de ligne. Pour le code, la référence
  est la sortie SHA-256 du précédent témoin Rbitnet 0.3.0. Les empreintes
  portent sur le texte UTF-8 ; ni poids ni texte des réponses ne sont inclus.
- [Checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
  converti localement en Q8_0 avec échelle commune à deux blocs de 32 valeurs.
  Le fichier exact du benchmark tiers n'est pas publié. Même GGUF et même
  tokenizer pour les deux versions de Rbitnet.
- Compilation identique : Rust 1.99.1, cible `x86_64-pc-windows-msvc`,
  `cargo build --offline --locked --release -p bitnet-server --bin rbitnet-server`,
  `CARGO_BUILD_JOBS=4`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_RELEASE_DEBUG=0`.
- Une chauffe séparée par version et par série, puis nouveau serveur pour
  chaque essai. Ordre alterné entre versions, inversé à chaque répétition.
  Un seul client, POST `/v1/chat/completions` non streamé, prompt déjà
  formaté envoyé comme unique message utilisateur, température 0, top_p 0,9,
  seed 42, aucun stop ajouté. Mesure entre envoi et réception complète,
  après chargement du modèle ; phases internes par deltas de `/metrics`.
  La charge concurrente de Windows n'est pas contrôlée ; aucun essai
  mesuré écarté.
- `RBITNET_BACKEND=cpu`, `RAYON_NUM_THREADS=4`, `RBITNET_MAX_CONCURRENT=1`,
  `RBITNET_CHAT_TEMPLATE={prompt}`, `RBITNET_MAX_SEQ=2048`.
  `RBITNET_PREFIX_KV`, `RBITNET_PREFIX_CACHE`, `RBITNET_SPECULATIVE`,
  `RBITNET_SESSIONS`, `RBITNET_CONTINUOUS_BATCHING` et
  `RBITNET_QWEN3_PAGED_Q8` à 0.
- Le premier tirage exploite les logits du préremplissage. À la limite de
  sortie, le candidat ne calcule plus les logits inutilisés du token suivant.
  Pour ce modèle et ces prompts d'un seul bloc, le compteur de matvec vaut
  `1 + (28 × 7 + 1) × passes`. Les débits divisent les totaux de tokens
  ou de passes par les totaux de secondes, pas la moyenne des ratios.
  Le débit de préfixe prend le même budget de 396 tokens dans les deux cas :
  chaque réponse du témoin commençait bien par le texte attendu.
- La voie tuilée de préremplissage s'applique aux matrices Q8_0 admissibles
  sur AVX-512. Le chemin par ligne de décodage conserve les calculs AVX2 ou
  AVX-512 existants et mutualise la sélection du noyau. Aucun test de débit
  sur GPU, ARM, MoE, autre quantification, ou contexte long n'est impliqué.

Recalcul : `python summarize.py` dans ce dossier, à partir de
[measurements.csv](measurements.csv), avec la seule bibliothèque standard.

| Fichier | SHA-256 |
|---|---|
| GGUF | `636dd1ee5e233ad49f0db4bbf2de1b680b0ab419a7f21bd95993f364cc4a2885` |
| tokenizer.json | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| Serveur main | `01d77dd2951130d9f3fc5a01ca6b3dbbe1703c289d4ebd66a6cd8d21e9a1d3cd` |
| Serveur candidat | `1936e3771987310e246ad4d6d37feaf9d1c18dbb8d6d3145c9fc35c9c72fb8b1` |
