# Témoin top-p hôte pour le sampler CUDA (#206)

Qwen3.5‑2B Q8_0 est servi par le chemin CUDA complet de Rbitnet sur RTX 4080 SUPER avec le pilote 610.88. L'essai compare le tri de référence et le sampler exact `RBITNET_CPU_TOP_P_HEAP=1` déjà livré dans #131. Les deux modes conservent le transfert des logits vers le CPU.

## Mesure HTTP

Ordre des processus ABBA. Un échauffement top-p sur chaque prompt après chaque chargement. Six requêtes mesurées par cellule, un seul client. Prompts de 21 et 210 tokens, 32 tokens générés, seed 42. Le top-p combine température 0,7, top-p 0,9 et pénalité de fréquence 0,1. Le contrôle multinomial utilise la même température sans filtre ni pénalité. Chaque échantillon contient le temps HTTP, les compteurs d'inférence et l'empreinte du texte.

| Mode | Prompt | HTTP tri / heap | Décodage tri / heap |
| --- | --- | ---: | ---: |
| Glouton | 21 | 191,38 / 206,16 ms | 143,0 / 159,0 ms |
| Glouton | 210 | 220,51 / 216,99 ms | 157,0 / 152,5 ms |
| Multinomial | 21 | 249,26 / 251,00 ms | 202,5 / 202,5 ms |
| Multinomial | 210 | 267,29 / 280,72 ms | 205,0 / 215,5 ms |
| Top-p et pénalité | 21 | 717,31 / 394,51 ms | 668,5 / 347,0 ms |
| Top-p et pénalité | 210 | 728,40 / 418,53 ms | 662,5 / 354,5 ms |

Le temps HTTP médian du top-p baisse de **45,0 %** sur le prompt court et de **42,5 %** sur le long. Sur les 72 requêtes, chaque combinaison de prompt et paramètres produit exactement le même texte, le même usage et le même motif d'arrêt dans les deux modes. Les plages top-p sont 658,31–888,70 ms et 329,43–615,43 ms sur le prompt court, 689,47–812,27 ms et 357,13–497,88 ms sur le long. Le contrôle sans top-p exerce le même code de sampling dans les deux variantes. Ses écarts de temps illustrent la dispersion de cette session.

Les deux modes rapatrient **993 280 octets/token** pour le sampling et **4 octets/token** pour le glouton. Les durées de copie par requête restent à mesurer par trace. Le microbenchmark de copie antérieur indique 130,4 µs pour un vecteur de 248 320 logits. À ce coût isolé, supprimer les 32 copies complètes économiserait de l'ordre de 4,17 ms sur la requête. Un gain de débit HTTP de 5 % à nombre de tokens fixe correspond à environ 18,8 à 19,9 ms d’économie sur les variantes top-p hôte optimisées. Cette juxtaposition donne un ordre de grandeur. Elle ne modélise ni le coût des synchronisations réelles ni un sampler CUDA.

## Suite de #206

Prendre le chemin heap hôte comme témoin performant. Le prototype CUDA doit mesurer le tri, la réduction ou un autre coût significatif au-delà de la copie. Le contrat actuel du top-p utilise notamment la somme F32 dans l'ordre du vocabulaire, un classement stable, puis un tirage Rust. La sélection gloutonne CUDA actuelle utilise une règle d'égalité distincte, donc elle ne remplace pas directement le cas `top_p=0`. L'API ne propose actuellement aucun `top_k` et refuse la génération JSON structurée tant qu'une grammaire compatible tokenizer n'est pas validée. Les critères encore ouverts sont une implémentation CUDA de sampling, l'isolation des synchronisations et transferts, puis la parité et le gain HTTP/SSE contre le meilleur témoin.

## Reproduction

Renseigner les chemins vers le serveur, la DLL CUDA, le GGUF et son tokenizer. Le [harnais](run.py) utilise le même protocole ABBA et écrit les mesures sous `target/cuda-sampler/` par défaut. `--output` permet de choisir le fichier JSON de destination.

```powershell
python -X utf8 docs/benchmarks/2026-12-10-cuda-sampler/run.py --server target/release/rbitnet-server.exe --dll 'path/to/rbitnet_cuda_quant64.dll' --model 'path/to/Qwen3.5-2B-Q8_0.gguf' --tokenizer 'path/to/tokenizer.json'
```

Les [72 observations](measurements.json) conservent les minutages, les deltas de compteurs et les empreintes des fichiers. Les données publiées omettent les chemins locaux et la variation de la jauge de débit cumulé, qui ne constitue pas un débit par requête.
