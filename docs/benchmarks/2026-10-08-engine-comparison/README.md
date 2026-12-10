# Comparaison historique des moteurs d'inférence

Ces captures datent du 8 octobre 2026. Les fichiers de résultats conservent les métriques et statuts disponibles, dont les cas incomplets ou refusés. Les fichiers de prompts décrivent les fixtures par leur identifiant, leurs tailles et leur ordre. Les scores de qualité correspondent aux contrôles synthétiques du harnais.

Les scripts `render_comparison_chart.py`, `render_size_chart.py` et `render_family_chart.py` peuvent régénérer les graphiques depuis les agrégats archivés avec Matplotlib.

Pour un nouveau passage, renseigner `RBITNET_BENCH_MANIFEST` avec le chemin d'un manifeste local contenant `rbitnet`, `llama_cpu`, `llama_gpu`, `ollama_url` et `threads`. Renseigner les chemins GGUF et tokenizers via les variables d'environnement du script de sweep choisi. Pour le sweep des tailles, `LLAMA32_1B_GGUF` et `LLAMA32_3B_GGUF` désignent deux fichiers distincts. Les nouvelles captures, fixtures et journaux sont écrits sous `target/engine-comparison/`.
