# Which kinds of games succeed at each development scale?

26,956 games. success_pct is a game's review-count percentile among games of the same tier and release year, so 0.5 is typical *for that tier*. Intervals are bootstrap 95% CIs.

Because success is ranked within each tier, it compares styles inside a tier, not tiers with each other. On the absolute scale (median total reviews per game, a proxy for units sold): AAA (big publishers) 3,110, Mid-size 236, Indie 203. See genre_reviews_by_tier.png and cluster_reviews_by_tier.png.

## A. Steam genres by tier

### AAA (big publishers)

| rank_in_tier | genre | games | mean_success | ci_low | ci_high | hit_rate |
|---|---|---|---|---|---|---|
| 1 | Free To Play | 34 | 0.701 | 0.594 | 0.800 | 0.559 |
| 2 | Action | 786 | 0.568 | 0.549 | 0.587 | 0.328 |
| 3 | Adventure | 457 | 0.562 | 0.536 | 0.589 | 0.333 |
| 4 | Sports | 81 | 0.500 | 0.440 | 0.560 | 0.247 |
| 5 | Racing | 58 | 0.496 | 0.429 | 0.559 | 0.190 |
| 6 | RPG | 360 | 0.494 | 0.463 | 0.524 | 0.253 |
| 7 | Simulation | 189 | 0.476 | 0.439 | 0.517 | 0.243 |
| 8 | Strategy | 308 | 0.449 | 0.418 | 0.480 | 0.185 |
| 9 | Casual | 106 | 0.365 | 0.316 | 0.417 | 0.132 |

### Mid-size

| rank_in_tier | genre | games | mean_success | ci_low | ci_high | hit_rate |
|---|---|---|---|---|---|---|
| 1 | Massively Multiplayer | 298 | 0.649 | 0.618 | 0.681 | 0.453 |
| 2 | Free To Play | 597 | 0.555 | 0.530 | 0.579 | 0.328 |
| 3 | RPG | 1,123 | 0.554 | 0.537 | 0.570 | 0.311 |
| 4 | Action | 2,169 | 0.542 | 0.529 | 0.554 | 0.313 |
| 5 | Racing | 311 | 0.541 | 0.511 | 0.571 | 0.296 |
| 6 | Simulation | 1,573 | 0.526 | 0.511 | 0.539 | 0.278 |
| 7 | Strategy | 1,438 | 0.522 | 0.506 | 0.537 | 0.269 |
| 8 | Adventure | 1,982 | 0.502 | 0.489 | 0.514 | 0.253 |
| 9 | Early Access | 358 | 0.501 | 0.470 | 0.532 | 0.268 |
| 10 | Sports | 394 | 0.492 | 0.464 | 0.521 | 0.239 |
| 11 | Casual | 1,337 | 0.421 | 0.406 | 0.437 | 0.159 |

### Indie

| rank_in_tier | genre | games | mean_success | ci_low | ci_high | hit_rate |
|---|---|---|---|---|---|---|
| 1 | Massively Multiplayer | 547 | 0.598 | 0.572 | 0.623 | 0.386 |
| 2 | Free To Play | 1,821 | 0.540 | 0.527 | 0.553 | 0.292 |
| 3 | RPG | 4,332 | 0.540 | 0.531 | 0.548 | 0.293 |
| 4 | Simulation | 4,902 | 0.537 | 0.529 | 0.546 | 0.306 |
| 5 | Strategy | 4,503 | 0.524 | 0.515 | 0.532 | 0.285 |
| 6 | Adventure | 9,173 | 0.510 | 0.504 | 0.516 | 0.260 |
| 7 | Action | 8,813 | 0.507 | 0.501 | 0.513 | 0.264 |
| 8 | Early Access | 1,641 | 0.486 | 0.472 | 0.501 | 0.233 |
| 9 | Racing | 637 | 0.482 | 0.462 | 0.503 | 0.228 |
| 10 | Casual | 7,434 | 0.469 | 0.462 | 0.475 | 0.210 |
| 11 | Sports | 799 | 0.455 | 0.436 | 0.472 | 0.179 |
| 12 | Violent | 76 | 0.347 | 0.299 | 0.398 | 0.053 |
| 13 | Gore | 59 | 0.334 | 0.279 | 0.389 | 0.051 |

## B. Learned clusters by tier

Clusters come from the fine-tuned text model's embeddings and are named by their most over-represented user tags. The embeddings were trained to predict success, so clusters group games by style *and* by success-related language.

Cluster key (short label = what the tags describe):

| cluster | most over-represented tags | games |
|---|---|---|
| Co-op shooters | Classic / Co-op / Third Person / FPS | 1,221 |
| Comedy games | Comedy / Funny / Arcade / Platformer | 1,824 |
| Cozy casual | Relaxing / Family Friendly / Casual / Arcade | 2,419 |
| Dating sims | Drama / Dating Sim / Visual Novel / Anime | 394 |
| Hard platformers | Arcade / Platformer / Difficult / Casual | 2,204 |
| Hidden object | Hidden Object / Mystery / Visual Novel / Psychological Horror | 2,400 |
| Horror exploration | Walking Simulator / Mystery / Psychological Horror / Point & Click | 1,878 |
| Management sims | Economy / City Builder / Management / Life Sim | 1,537 |
| Online multiplayer | PvP / Multiplayer / Free to Play / Online Co-Op | 2,158 |
| Retro arcade | Arcade / Free to Play / Multiplayer / Retro | 2,209 |
| Roguelikes | Rogue-lite / Rogue-like / Fantasy / RPG | 2,436 |
| Romance visual novels | Romance / Drama / Visual Novel / Anime | 987 |
| Story adventures | Mystery / Point & Click / Dark / Story Rich | 2,217 |
| Survival crafting | Base-Building / Crafting / Open World / Survival | 2,032 |
| War games | World War II / Wargame / Military / War | 1,040 |

### AAA (big publishers)

| rank_in_tier | cluster | games | mean_success | ci_low | ci_high |
|---|---|---|---|---|---|
| 1 | Co-op shooters | 321 | 0.736 | 0.713 | 0.757 |
| 2 | Survival crafting | 138 | 0.711 | 0.671 | 0.749 |
| 3 | Online multiplayer | 110 | 0.559 | 0.515 | 0.603 |
| 4 | Management sims | 38 | 0.490 | 0.415 | 0.565 |
| 5 | Story adventures | 74 | 0.483 | 0.419 | 0.544 |
| 6 | War games | 268 | 0.424 | 0.393 | 0.452 |
| 7 | Comedy games | 43 | 0.384 | 0.315 | 0.459 |
| 8 | Roguelikes | 151 | 0.368 | 0.329 | 0.406 |
| 9 | Retro arcade | 90 | 0.361 | 0.315 | 0.411 |
| 10 | Romance visual novels | 64 | 0.276 | 0.223 | 0.331 |
| 11 | Cozy casual | 37 | 0.222 | 0.158 | 0.285 |
| 12 | Hidden object | 40 | 0.192 | 0.144 | 0.242 |

### Mid-size

| rank_in_tier | cluster | games | mean_success | ci_low | ci_high |
|---|---|---|---|---|---|
| 1 | Co-op shooters | 537 | 0.801 | 0.785 | 0.818 |
| 2 | Survival crafting | 443 | 0.714 | 0.691 | 0.735 |
| 3 | Online multiplayer | 537 | 0.609 | 0.587 | 0.630 |
| 4 | Management sims | 278 | 0.551 | 0.520 | 0.581 |
| 5 | Story adventures | 365 | 0.531 | 0.502 | 0.558 |
| 6 | War games | 467 | 0.497 | 0.471 | 0.520 |
| 7 | Romance visual novels | 283 | 0.480 | 0.451 | 0.513 |
| 8 | Horror exploration | 174 | 0.442 | 0.403 | 0.480 |
| 9 | Comedy games | 281 | 0.438 | 0.406 | 0.468 |
| 10 | Dating sims | 122 | 0.428 | 0.383 | 0.473 |
| 11 | Retro arcade | 433 | 0.425 | 0.402 | 0.451 |
| 12 | Roguelikes | 521 | 0.423 | 0.400 | 0.446 |
| 13 | Hard platformers | 277 | 0.352 | 0.325 | 0.380 |
| 14 | Hidden object | 409 | 0.332 | 0.309 | 0.355 |
| 15 | Cozy casual | 542 | 0.307 | 0.287 | 0.327 |

### Indie

| rank_in_tier | cluster | games | mean_success | ci_low | ci_high |
|---|---|---|---|---|---|
| 1 | Co-op shooters | 363 | 0.813 | 0.793 | 0.835 |
| 2 | Survival crafting | 1,451 | 0.720 | 0.707 | 0.734 |
| 3 | Online multiplayer | 1,511 | 0.645 | 0.630 | 0.658 |
| 4 | Management sims | 1,221 | 0.575 | 0.559 | 0.590 |
| 5 | Story adventures | 1,778 | 0.570 | 0.558 | 0.584 |
| 6 | War games | 305 | 0.504 | 0.469 | 0.535 |
| 7 | Comedy games | 1,500 | 0.503 | 0.488 | 0.516 |
| 8 | Horror exploration | 1,683 | 0.498 | 0.485 | 0.511 |
| 9 | Romance visual novels | 640 | 0.495 | 0.474 | 0.516 |
| 10 | Dating sims | 272 | 0.479 | 0.447 | 0.510 |
| 11 | Roguelikes | 1,764 | 0.470 | 0.457 | 0.482 |
| 12 | Retro arcade | 1,686 | 0.460 | 0.447 | 0.472 |
| 13 | Hidden object | 1,951 | 0.397 | 0.386 | 0.409 |
| 14 | Hard platformers | 1,912 | 0.369 | 0.357 | 0.380 |
| 15 | Cozy casual | 1,840 | 0.348 | 0.337 | 0.360 |

## C. Model comparison (test set, Spearman with 95% CI)

| model | tier | n | spearman | ci_low | ci_high |
|---|---|---|---|---|---|
| baseline_genres | all | 2,696 | 0.236 | 0.199 | 0.270 |
| baseline_genres | aaa | 141 | 0.365 | 0.219 | 0.506 |
| baseline_genres | mid | 567 | 0.282 | 0.206 | 0.353 |
| baseline_genres | indie | 1,988 | 0.214 | 0.171 | 0.254 |
| fusion_text_image | all | 2,696 | 0.432 | 0.403 | 0.463 |
| fusion_text_image | aaa | 141 | 0.581 | 0.456 | 0.692 |
| fusion_text_image | mid | 567 | 0.525 | 0.452 | 0.582 |
| fusion_text_image | indie | 1,988 | 0.395 | 0.359 | 0.433 |
| image_clip_mlp | all | 2,696 | 0.309 | 0.274 | 0.344 |
| image_clip_mlp | aaa | 141 | 0.422 | 0.277 | 0.551 |
| image_clip_mlp | mid | 567 | 0.351 | 0.279 | 0.422 |
| image_clip_mlp | indie | 1,988 | 0.295 | 0.252 | 0.334 |
| text_distilbert | all | 2,696 | 0.397 | 0.361 | 0.428 |
| text_distilbert | aaa | 141 | 0.558 | 0.436 | 0.665 |
| text_distilbert | mid | 567 | 0.504 | 0.434 | 0.565 |
| text_distilbert | indie | 1,988 | 0.354 | 0.313 | 0.393 |
