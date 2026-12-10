# Experts MoE sur disque avec un budget de cache borné

Premier essai sur GPT‑OSS‑20B et GLM‑4.7‑Flash, avec leurs GGUF Q4_K_M sur le volume `D:`. Le rejeu utilise les [traces HTTP de Rbitnet](../2026-10-04-expert-policies/README.md). À chaque essai, la fréquence des experts est calculée sur deux familles de prompts, puis la troisième est rejouée avec les mêmes IDs d'experts. Les répétitions d'une famille restent ensemble. Les trois variantes disposent du même budget en octets pour les poids routés. La partie qui reste après réservation des experts est gérée par LRU.

## Lectures logiques estimées

Moyennes en Mo par étape de décodage pour le prompt code, sur deux répétitions après le premier passage. La configuration réserve soit 0 %, soit 50 % du cache total pour les experts résidents. Les octets de chargement initial des experts résidents sont comptés séparément des lectures pendant la requête.

| Cache des experts | GPT‑OSS LRU | GPT‑OSS 50 % réservé | GLM LRU | GLM 50 % réservé |
| --- | ---: | ---: | ---: | ---: |
| 512 Mio | 1 269 | 1 203 | 1 048 | 889 |
| 2 Gio | 576 | 794 | 474 | 541 |
| 8 Gio | 18 | 23 | 90 | 130 |

Sur les trois familles, réserver des experts aide à 512 Mio. À 2 Gio, les politiques à 25 % et 50 % augmentent les lectures de décodage estimées sur les deux modèles. Les deux tailles de groupe GLM sont comptées en octets réels. Le contrôle LRU retrouve le compteur d'octets du simulateur de référence sur les 1 000 premiers événements de chaque modèle à 512 Mio.

## Lectures du volume `D:`

Pour chaque modèle, 32 groupes distincts issus des défauts de cache LRU sur le scénario code à 2 Gio. Chaque groupe lit les trois projections aux offsets GGUF réels, séquentiellement, au moyen d'appels synchrones. Les tranches non tamponnées sont alignées sur 4 Kio et leurs poids utiles sont comparés octet par octet aux lectures ordinaires avant de chronométrer. Quatre passages par mode alternent l'ordre des mesures. Le mode à chaud relit des plages déjà chargées dans le cache de fichiers Windows.

| Modèle | Lecture non tamponnée | Temps par groupe p50 / p95 | Lecture à chaud |
| --- | ---: | ---: | ---: |
| GPT‑OSS | 4,63 Go/s | 2,76 / 3,25 ms | 12,28 Go/s |
| GLM | 3,46 Go/s | 1,65 / 1,86 ms | 15,08 Go/s |

Si chaque défaut LRU à 2 Gio atteignait le disque au débit non tamponné relevé, les lectures sérielles occuperaient environ 125 ms par étape sur GPT‑OSS et 137 ms sur GLM, avant le calcul et les transferts GPU. Ce calcul rapproche les mesures de deux bancs distincts. Un serveur peut recouvrir une partie des lectures avec du calcul, et le cache de fichiers peut servir des défauts du cache d'experts. Le coût au premier token et le débit du serveur restent à mesurer.

Le prochain prototype mérite de traiter le disque comme un niveau de capacité derrière la RAM et la VRAM. Sur ces traces, une réservation d'experts globale à 2 Gio détériore la base LRU. Une étude de prochain niveau devrait mesurer les lectures effectivement servies par la RAM et celles servies par le disque avant de décider du placement. Les chiffres ci-dessus couvrent ces deux GGUF et ce corpus.

[Données du rejeu](replay.json) · [Données des lectures](io.json)

## Reproduction

Sur Windows, avec le module Python `gguf` et le manifeste pointant vers les GGUF locaux. Depuis la racine du dépôt.

```powershell
New-Item -ItemType Directory -Force target/moe-ssd-experiment | Out-Null
python -B docs/benchmarks/2026-12-10-moe-ssd/replay.py --output target/moe-ssd-experiment/replay.json
python -B docs/benchmarks/2026-12-10-moe-ssd/measure_io.py --replay target/moe-ssd-experiment/replay.json --models docs/benchmarks/2026-10-03-parity-round2/manifest.json --output target/moe-ssd-experiment/io.json
```
