# How to demonstrate CineSparse

## 1-minute introduction
"Our research question is whether genres and release year can improve the top-ten recommendations of Neural Matrix Factorization when a user has limited positive interaction history. We evaluate four models on MovieLens 1M, deliberately reducing only the training-positive interactions while keeping held-out users and candidate rules fixed."

## What to show
1. Open the report and identify the 80/10/10 chronological split; ratings four and five are positive.
2. Open the architecture diagram. Explain GMF (element-wise product of embeddings), MLP (nonlinear relationship), and metadata dense layer (18 multi-hot genres + normalized year).
3. Show tuning.csv and the loss curves. Explain why validation NDCG, not test scores, determined the checkpoint and chosen hyperparameters.
4. Show test_metrics.csv and the ranking comparison figure. State the actual comparison, including if a baseline outperforms the neural models. Do not claim statistical significance.
5. Start the application. Switch between Hybrid NeuMF and NeuMF, then change the training retention from 100% to 10%. Change the user ID to demonstrate personalized ranking.
6. Start the API. Open /docs, select GET /recommend/{user_id}, click Try it out, enter user_id 1, model hybrid, level 10, k 10, and Execute. Explain the JSON fields.
7. Show the passing automated tests and live HTTP evidence.

## Likely questions
- Why 4–5 stars only? They represent positive preference signals. Ratings 1–3 do not become training negatives.
- Why unseen negatives? BCE requires contrasting examples; unseen does not imply a real dislike, so this is a sampled learning assumption.
- Why chronological split? To avoid learning from events after the held-out time for each user. Future-rated ID existence is used retrospectively to avoid false-negative sampling; the limitation is disclosed.
- Why NDCG@10? It measures not just retrieval but the order of positive recommendations, rewarding relevant items ranked near the top.
- Why coverage? It quantifies catalogue diversity, not recommendation correctness.
- Does high validation NDCG imply high full-catalogue test NDCG? No: validation ranks a fixed sampled set while the full test ranks thousands of candidates.
- Does metadata always help? The answer depends on actual measured rows across training levels; small observed differences are not proof of a significant effect.
- Can you recommend for a genuinely new user? No learned representation is available; the demo uses a popularity fallback for a known user without positive training history.
- Why not accuracy or confusion matrix? The main task is top-k ranking, not classification of balanced examples.
