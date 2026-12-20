# DÃ©marrage en 5 minutes (Rbitnet)

Pour Qwen4 35B A3B sous Windows, utilisez [lâ€™archive CUDA](WINDOWS_CUDA.md) avec `RBITNET_BACKEND=hybrid`. Depuis la v0.3.3, le moteur adapte les rÃ©glages au GPU et Ã  la mÃ©moire disponible. Pour conserver les anciens rÃ©glages, utilisez `RBITNET_QWEN4_CUDA_AUTO=0`.

> Guide **secondaire** en franÃ§ais. La doc et le site sont en **anglais** par dÃ©faut :
> [GET_STARTED.md](GET_STARTED.md) Â· [site docs](../website/docs/).

Ce guide sâ€™adresse aux personnes qui veulent **un serveur local** type OpenAI, sans lire tout
`ENV_REFERENCE.md` au premier lancement.

## PrÃ©requis

- **Windows, Linux ou macOS** avec ~4 Go de RAM libres pour un petit modÃ¨le quantifiÃ© (Q4_K_M).
- Un dossier disque pour les poids (â‰ˆ700 Moâ€“1,5 Go pour TinyLlama Q4_K_M selon la source).

## Ã‰tapes

1. **Installer** le CLI et le serveur depuis une [release GitHub](https://github.com/azerothl/Rbitnet/releases)
   ou depuis les binaires que vous avez compilÃ©s (`rbitnet`, `rbitnet-server`).

2. **TÃ©lÃ©charger un modÃ¨le** recommandÃ© pour dÃ©buter :

   ```bash
   rbitnet models install tinyllama-1.1b-chat-q4-k-m --dir ./models
   ```

3. **Ã‰crire `rbitnet.toml`** avec les chemins rÃ©solus (Ã©vite de rÃ©pÃ©ter les variables dâ€™environnement) :

   ```bash
   rbitnet up tinyllama-1.1b-chat-q4-k-m --dir ./models
   ```

   Sous PowerShell, vous pouvez aussi utiliser `rbitnet quickstart â€¦ --write-config`.

4. **Lancer le serveur** :

   ```bash
   rbitnet serve
   ```

   Interface web locale : URL affichÃ©e au dÃ©marrage (`/ui`).

5. **Tester sans GPU ni GGUF** (stub HTTP) :

   ```bash
   RBITNET_STUB=1 rbitnet serve
   ```

## Attentes rÃ©alistes

- Lâ€™infÃ©rence **CPU pure** est lente sur les grands modÃ¨les ; TinyLlama reste raisonnable pour un test.
- Les modÃ¨les du catalogue exposent **`golden_tier`** dans `data/compatible_models.json` :
  `verified_golden` lorsquâ€™une preuve de paritÃ© (golden llama.cpp) est tenue Ã  jour ;
  `best_effort` sinon (charge utile toujours Llama-compatible, sans golden obligatoire).
  Voir `docs/GOLDEN_TESTS.md`.

## DÃ©pannage express

- **Â« tokenizer missing Â»** : placez `tokenizer.json` Ã  cÃ´tÃ© du `.gguf` ou dÃ©finissez `RBITNET_TOKENIZER`.
- **Â« model not loaded Â»** : vÃ©rifiez `model = "â€¦"` dans `rbitnet.toml` ou `RBITNET_MODEL`.
- **MÃ©moire** : rÃ©duisez la taille du modÃ¨le (quantization plus petite) ou fermez les autres applications.

Pour les limites produit connues : `docs/LIMITATIONS.md`.
