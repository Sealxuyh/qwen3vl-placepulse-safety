"""Shared, frozen pieces for the Place Pulse 2.0 safety study (used by both tracks).

votes       read Place Pulse votes (raw MIT export or Dubey CSV)
prepare     build train/val/test pair files and the frozen splits
city_stats  per-city counts to choose a study area
prompts     the preregistered baseline prompt and a prompt-file loader
scoring     the one scoring method: P(A) vs P(B) next-token, both image orders
compare     paired comparison of two predictions.csv files (CI, McNemar, t-test)
"""
