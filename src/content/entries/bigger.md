---
title: A model 42 times bigger did worse
label: Bigger, worse
date: 2024-11-01
period: November 2024
kind: failure
confidence: 0.42
story: bigger
---

We retrained the hurricane detector with YOLOv8l, at 250 MB instead of 6 MB. It reached 0.355 mAP50. The small one had reached 0.386. The big run logged only 36 of its 50 epochs and was checked on different tiles, so it wasn't a fair fight. It still didn't fix having too little data.
