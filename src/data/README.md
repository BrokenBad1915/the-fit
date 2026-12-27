- `tiles.json`: six satellite tiles that were kept out of training. `truth` holds the hand-drawn boxes and `saved` the
  model's own boxes above 0.05 confidence, as `[kind, score, left, top, right, bottom]`. `kind` indexes `KINDS` in `src/lib/boxes.ts`.
- `training.json`: mAP50 on the checking tiles after each epoch, for YOLOv8n (`small`) and YOLOv8l (`large`).
