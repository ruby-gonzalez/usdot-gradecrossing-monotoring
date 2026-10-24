# E33: a local VLM reviewing the CHECK queue (Qwen3-VL, MLX 4-bit)

Each item: the empty crossing + 3 frames over the item, rail zone red, too-close areas orange. The VLM describes the scene and picks a category; A (stopped on the tracks), B (stopped right next to them) and E (non-vehicle object) stay in the queue, C (passing), D (waiting back from the tracks) and F (nothing / light) are dropped.

Queue items: 60 (logistic-regression queue 53, kNN queue 25); false 45, real 12, unlabelled 3. Debris: 24 pasted objects, 6 controls.

## Summary

| Model and input | Real items kept | False items dropped | Events added beyond YOLO (of 14) | Debris kept / named | Controls kept | Seconds per item |
|---|---|---|---|---|---|---|
| Qwen3-VL-8B, MLX 4-bit on the Mac, 4 separate images (90 items) | 8/12 | 16/45 | 10 | 21/12 of 24 | 5/6 | 15 |
| Qwen3-VL-4B, MLX 4-bit on the Mac, 4 separate images (90 items) | 7/12 | 21/45 | 9 | 23/14 of 24 | 5/6 | 9 |
| Qwen3-VL-8B, full precision on a Colab L4, one 2x2 collage (same 3 frames) (90 items) | 4/12 | 40/45 | 4 | 13/11 of 24 | 2/6 | 6 |
| Qwen3-VL-8B, full precision on a Colab L4, one 3x3 collage (8 frames) (90 items) | 1/12 | 41/45 | 1 | 9/8 of 24 | 0/6 | 6 |
| Qwen3-VL-8B, full precision on a Colab L4, 4 separate images (90 items) | 6/12 | 29/45 | 6 | 21/13 of 24 | 5/6 | 6 |

## Qwen3-VL-8B, MLX 4-bit on the Mac, 4 separate images (90 items, median 15 s per item)

### Categories by truth

| Truth | n | A | B | C | D | E | F | none | Kept (A, B, E) |
|---|---|---|---|---|---|---|---|---|---|
| real | 12 | 1 | 7 | 3 | 1 | 0 | 0 | 0 | 8 (67%) |
| false | 45 | 3 | 26 | 16 | 0 | 0 | 0 | 0 | 29 (64%) |
| unlabelled | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 3 (100%) |
| debris | 24 | 2 | 7 | 2 | 1 | 12 | 0 | 0 | 21 (88%) |
| control | 6 | 0 | 5 | 1 | 0 | 0 | 0 | 0 | 5 (83%) |

### The queue after the VLM filter (Track 1)

| Queue | Items / h before → after | Real items kept | False items dropped | Unlabelled kept | Events added beyond YOLO before → after |
|---|---|---|---|---|---|
| logistic regression (published) | 14.1 → 9.3 | 7/10 | 15/43 | 0/0 | 14 → 10 |
| kNN k=50, 0.6 | 6.6 → 4.0 | 8/12 | 6/10 | 3/3 | 14 → 10 |
| union | 15.9 → 10.6 | 8/12 | 16/45 | 3/3 | 14 → 10 |

### Pasted debris

| Object | Night / day | Called E (object) | Kept (A, B, E) |
|---|---|---|---|
| cardboard box | 6 | 2 | 5 |
| cone | 6 | 2 | 5 |
| rubbish bag | 6 | 5 | 6 |
| tyre | 6 | 3 | 5 |

### Every queue item

| Item | Recording | Seconds | Truth | Clips | Category | Description |
|---|---|---|---|---|---|---|
| q000 | 10th_DSCF0270 | 87–107 | real | near_foul_zone | B | A dark-colored SUV is stopped on the right side of the tracks, positioned within the orange-outlined area next to the red tracks. It remains stationary in all three subsequent images (2-4), indicating it is not moving th |
| q001 | 10th_DSCF0302 | 113–133 | real | near_foul_zone | B | A dark sedan is stopped on the right side of the tracks, positioned within the orange area next to the red-marked tracks. It remains stationary in all three subsequent images (2, 3, and 4), indicating it is not moving or |
| q002 | 10th_DSCF0304 | 2–6 | false | moving_normal | C | In images 2-4, vehicles are moving through the orange and red outlined areas near the tracks, indicating they are driving past rather than stopping or lingering. The vehicles are in motion between the frames, not station |
| q003 | 10th_DSCF0304 | 77–81 | false | moving_normal | C | A dark vehicle enters the frame in image 2, moving across the orange-outlined area adjacent to the tracks. It continues to move forward through the orange and red zones in images 3 and 4, passing through the crossing are |
| q004 | 10th_DSCF0304 | 237–247 | false | near_behind_stop_line, moving_normal, moving_normal | C | A dark-colored sedan enters the orange zone next to the tracks in image 2, moves forward across the orange and red zones in image 3, and continues moving out of the orange/red zone in image 4. The vehicle is not stopped  |
| q005 | 10th_DSCF0311 | 31–47 | false | moving_normal | B | In images 2-4, a silver SUV is parked on the right side of the road, positioned very close to the railway tracks, within the orange-outlined area. It does not move between the images. There is no vehicle on or inside the |
| q006 | 10th_DSCF0311 | 71–76 | false | moving_normal | B | A silver SUV is stopped across the tracks, partially within the orange area and touching the red area. It remains stationary in images 2, 3, and 4, indicating it is not moving through the crossing. |
| q007 | 10th_DSCF0311 | 100–127 | false | moving_normal, moving_normal | A | In images 2-4, a silver SUV is stopped on the crossing, positioned directly on the railway tracks (within the red area). It remains stationary across all three images, indicating it is not moving. The orange areas highli |
| q008 | 10th_DSCF0311 | 327–331 | unlabelled |  | B | A silver SUV enters the orange zone next to the tracks in image 2 and moves forward into the red zone by image 4, partially obscuring the tracks. It is not fully stopped on the tracks but is positioned very close to them |
| q009 | 10th_DSCF0311 | 346–350 | false | moving_normal | C | A black SUV enters the crossing from the left, moving across the orange and red zones. It is fully within the orange area (next to the tracks) in image 3, and then moves out of the orange zone by image 4, having passed t |
| q010 | 10th_DSCF0311 | 352–356 | unlabelled |  | B | A white SUV enters the crossing from the right, moving across the tracks (red area) and into the orange zone next to the tracks. It is partially within the orange area in image 3 and moves further into the orange area in |
| q011 | 10th_DSCF0311 | 390–394 | false | moving_normal | C | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A silver sedan enters the orange zone in image 3, and a silver SUV enters the orange zone in image 4, both moving  |
| q012 | 10th_DSCF0311 | 403–412 | false | moving_slow_or_brief_stop, moving_normal | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. Specifically, a black sedan enters the orange zone in image 2, moves further into the orange zone in image 3, and  |
| q013 | 10th_DSCF0311 | 555–560 | false | moving_normal | B | A dark green SUV enters the frame in image 2, stops across the tracks within the orange area, and remains stationary through image 3 and image 4. It does not enter the red area (the tracks themselves). The vehicle is cle |
| q014 | 10th_DSCF0320 | 39–44 | false | moving_normal | B | In images 2-4, a white SUV is seen entering the orange area next to the tracks, then a dark pickup truck follows, also entering the orange area. The vehicles are not inside the red area (tracks) but are positioned very c |
| q015 | 10th_DSCF0344 | 570–578 | false | moving_normal | B | In images 2-4, a red car enters the orange area next to the tracks and moves forward slightly between images 2 and 4, remaining within the orange zone. It does not enter the red area (tracks). The vehicle is moving, not  |
| q016 | 10th_DSCF0344 | 580–600 | false | moving_normal | B | In images 2-4, a black SUV is positioned within the orange area, very close to the red-outlined tracks, indicating it is dangerously near the tracks. The SUV moves slightly forward between images 2 and 4, but remains in  |
| q017 | 10th_DSCF0348 | 270–277 | real | on_track_slow_long, near_foul_zone | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. Specifically, a black pickup truck is stopped in the orange area in image 2, and a black sedan is also in the oran |
| q018 | 10th_DSCF0348 | 411–434 | real | moving_normal, near_foul_zone | B | A black SUV is stopped on the right side of the railway crossing, positioned within the orange area next to the tracks (touching the red area). It remains stationary in all three subsequent images (2, 3, and 4), indicati |
| q019 | 10th_DSCF0348 | 449–453 | real | on_track_full | B | A blue Jeep is stopped on the right side of the crossing, positioned within the orange area next to the red-marked tracks. It remains stationary in all three subsequent images (2-4). |
| q020 | 10th_DSCF0373 | 151–155 | false | moving_normal | B | A dark SUV enters the orange zone next to the tracks in image 2, moves slightly forward into the orange area in image 3, and continues moving forward in image 4, remaining within the orange zone but not entering the red  |
| q021 | 10th_DSCF0373 | 172–178 | false | near_behind_stop_line | B | In images 2-4, a dark sedan is positioned very close to the tracks, partially within the orange area and touching the red area. It moves slightly forward between images 2 and 3, then appears to be stationary or moving ve |
| q022 | 10th_DSCF0373 | 441–445 | false | moving_normal | B | A dark grey SUV is stopped in the orange area immediately adjacent to the red-marked railway tracks. It remains stationary in this position across images 2, 3, and 4, indicating it is not moving forward onto the tracks. |
| q023 | 10th_DSCF0375 | 123–136 | false | moving_normal, moving_normal, moving_slow_or_brief_stop | B | In images 2-4, a white van enters the frame and progressively moves across the orange-outlined area adjacent to the tracks, eventually occupying the orange zone and partially overlapping the red track area by image 4. It |
| q024 | 10th_DSCF0375 | 381–391 | false | moving_slow_or_brief_stop | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A white SUV enters the orange zone in image 2, and a silver pickup truck enters the orange zone in image 3, both p |
| q025 | 10th_DSCF0375 | 418–422 | false | moving_normal | B | In images 2-4, a dark-colored sedan is parked on the right side of the road, positioned very close to the railway tracks, within the orange-outlined area. It does not move between the images. The red area (the tracks the |
| q026 | 10th_DSCF0375 | 436–441 | false | moving_normal | B | In images 2-4, a dark-colored sedan is visible parked or stopped in the orange-outlined area immediately adjacent to the red railway tracks. It does not move significantly between the frames, remaining in the same positi |
| q027 | 10th_DSCF0375 | 465–469 | false | moving_normal | A | A black pickup truck is stopped across the railway tracks, positioned within the red and orange outlined areas. It remains stationary in images 2, 3, and 4, indicating it is not moving through or past the crossing. |
| q028 | 10th_DSCF0375 | 478–482 | false | moving_normal | B | A white SUV enters the crossing from the left, moving across the orange-outlined area adjacent to the tracks (red area). It is partially within the orange zone and moves forward between images 2 and 4, eventually exiting |
| q029 | 10th_DSCF0375 | 484–489 | false | near_behind_stop_line | C | In images 2-4, a dark pickup truck enters the frame and moves across the crossing, passing through the orange-outlined area next to the tracks and then over the red-outlined tracks themselves. The truck is moving and doe |
| q030 | 10th_DSCF0375 | 493–500 | false | near_behind_stop_line, moving_normal | B | In images 2-4, a dark-colored sedan enters the orange area next to the tracks, moving forward and partially overlapping the red track area. It continues to move forward in image 3 and is almost fully out of the orange/re |
| q031 | 10th_DSCF0390 | 6–11 | false | moving_normal | B | A dark grey pickup truck enters the scene in image 2 and moves forward across the orange-marked area next to the tracks, partially overlapping the red area by image 4. It does not enter the red area (tracks) and does not |
| q032 | 10th_DSCF0390 | 225–231 | real | near_foul_zone | A | A black sedan is stopped across the railway tracks, positioned within the red area outlined in images 2-4. It does not move significantly between the frames, remaining stationary on the tracks. |
| q033 | bicentennial_DSCF0009 | 472–476 | real | near_exit_side | C | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A red SUV is in the orange zone in image 2, a black SUV enters the orange zone in image 3, and a white sedan enter |
| q034 | bicentennial_DSCF0015 | 120–124 | false | moving_normal | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A black pickup truck is in the orange area in image 2, and a red SUV enters the orange area in image 4. The vehicl |
| q035 | bicentennial_DSCF0015 | 181–185 | false | moving_normal | C | In images 2-4, a white pickup truck is visible driving across the crossing, positioned within the orange area next to the red tracks. It moves forward between the images, passing from the left side of the frame toward th |
| q036 | bicentennial_DSCF0015 | 206–216 | false | moving_normal | C | In images 2-4, a dark grey SUV is seen driving across the crossing, moving from left to right. It enters the orange area (adjacent to the red tracks) in image 2, passes through it in image 3, and is exiting the orange ar |
| q037 | bicentennial_DSCF0015 | 218–222 | false | moving_normal | C | A dark grey sedan enters the crossing from the left in image 2, moving across the red and orange zones. It is followed by a maroon taxi in image 3, which also crosses the tracks. Both vehicles are clearly moving through  |
| q038 | bicentennial_DSCF0015 | 249–254 | false | moving_normal | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks, indicating proximity to the danger zone. The vehicles are moving through the crossing area, not stationary. For ex |
| q039 | bicentennial_DSCF0015 | 359–364 | false | moving_normal | C | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A black sedan enters the orange zone in image 3, and a black SUV enters the orange zone in image 4, both moving fo |
| q040 | bicentennial_DSCF0022 | 193–199 | false | moving_normal | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A silver SUV enters the orange zone in image 2, moves further into the orange zone in image 3, and then moves out  |
| q041 | bicentennial_DSCF0022 | 201–206 | false | moving_normal, moving_normal | A | In image 2, a yellow truck is stopped directly on the tracks (within the red area). In image 3, the truck has moved slightly forward, and in image 4, it has moved further, partially off the tracks but still very close. T |
| q042 | bicentennial_DSCF0022 | 337–343 | false | moving_slow_or_brief_stop | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A black pickup truck is in the orange area in image 2, and a grey sedan is in the orange area in image 3. The vehi |
| q043 | bicentennial_DSCF0022 | 454–458 | false | moving_normal | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A silver SUV enters the orange zone in image 3, and a white pickup truck enters the orange zone in image 4. The ve |
| q044 | bicentennial_DSCF0053 | -0–5 | false | moving_normal | B | In images 2-4, vehicles are positioned very close to the railway tracks, with some (like the black SUV in image 3 and the white SUV in image 4) appearing to be within or touching the orange and red outlined zones. The ve |
| q045 | bicentennial_DSCF0053 | 354–359 | false | moving_normal | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A grey sedan enters the orange zone in image 2, a white SUV crosses the orange zone in image 3, and a white sedan  |
| q046 | bicentennial_DSCF0053 | 430–434 | false | moving_normal | B | In images 2-4, vehicles are present in the orange areas adjacent to the red tracks, indicating they are too close to the tracks. The vehicles are moving forward across the crossing, not stationary. The orange outlines hi |
| q047 | bicentennial_DSCF0053 | 454–459 | false | moving_normal | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A white SUV enters the orange zone in image 3 and moves forward, while a white pickup truck is partially in the or |
| q048 | bicentennial_DSCF0064 | 486–490 | false | moving_normal | C | In images 2-4, a white pickup truck is seen driving through the orange and red outlined areas near the tracks, moving from left to right and exiting the frame by image 4. The vehicle is not stopped and does not remain in |
| q049 | bicentennial_DSCF0064 | 500–506 | false | moving_normal | C | A dark-colored vehicle enters the frame from the left in image 4, moving across the orange and red outlined areas near the tracks. It is not stopped or lingering; it is actively moving through the crossing area. The vehi |
| q050 | bicentennial_DSCF0064 | 509–517 | false | moving_normal | C | In images 2-4, a vehicle is visible driving through the crossing area, passing over or very near the red and orange outlined zones. It moves from left to right across the frame between the images, indicating it is not st |
| q051 | bicentennial_DSCF0066 | 339–352 | real | near_foul_zone, near_foul_zone | B | In images 2-4, a vehicle is visible on the road adjacent to the tracks, positioned within the orange outlined area next to the red tracks. It moves slightly forward between the images, indicating it is not stationary. It |
| q052 | bicentennial_DSCF0066 | 372–380 | real | on_track_slow_long | C | A dark sedan enters the frame from the bottom left, moving forward across the orange and red outlined zones. It is clearly not stopped on the tracks (red area) but is positioned very close to them, within the orange zone |
| q053 | bicentennial_DSCF0066 | 441–448 | real | near_foul_zone | D | In images 2-4, a vehicle (appears to be a dark SUV or sedan) enters the frame from the bottom left, moving forward across the orange-outlined area adjacent to the red tracks. It does not enter the red area (tracks) and m |
| q054 | bicentennial_DSCF0066 | 475–518 | real | near_foul_zone, near_foul_zone, moving_normal | C | In images 2-4, a vehicle is visible driving across the crossing, entering and then exiting the orange and red outlined areas. It is not stopped or lingering; it moves through the scene. The vehicle is clearly on the trac |
| q055 | bicentennial_DSCF0350 | 45–51 | false | moving_normal | C | In images 2-4, vehicles are present near the tracks but are not inside the red area. A white car is in the orange area in image 2, moving forward and exiting the orange zone by image 4. An orange bus and a black car also |
| q056 | bicentennial_DSCF0350 | 535–542 | false | moving_normal | C | In images 2-4, a silver sedan enters the frame from the left and moves forward, partially entering the orange area next to the tracks. It does not enter the red area (tracks) and moves out of the orange area by image 4.  |
| q057 | bicentennial_DSCF0384 | 29–39 | false | moving_normal, moving_normal | C | In images 2-4, vehicles are present in or very near the orange and red outlined areas next to the tracks. A white car with a bicycle rack is in the foreground, partially within the orange zone, and a dark SUV is directly |
| q058 | bicentennial_DSCF0385 | 403–418 | real | near_foul_zone, near_foul_zone | B | In images 2-4, vehicles are present in the orange and red outlined areas next to the tracks, indicating they are too close to the tracks. The vehicles are moving forward through the crossing area, not stationary. The red |
| q059 | bicentennial_DSCF0385 | 420–434 | unlabelled |  | B | In images 2-4, vehicles are present in the orange areas adjacent to the tracks, and they move forward between the images, indicating they are not stationary. No vehicle is inside the red area (on the tracks). The vehicle |

## Qwen3-VL-4B, MLX 4-bit on the Mac, 4 separate images (90 items, median 9 s per item)

### Categories by truth

| Truth | n | A | B | C | D | E | F | none | Kept (A, B, E) |
|---|---|---|---|---|---|---|---|---|---|
| real | 12 | 0 | 7 | 5 | 0 | 0 | 0 | 0 | 7 (58%) |
| false | 45 | 4 | 20 | 21 | 0 | 0 | 0 | 0 | 24 (53%) |
| unlabelled | 3 | 0 | 2 | 1 | 0 | 0 | 0 | 0 | 2 (67%) |
| debris | 24 | 5 | 4 | 1 | 0 | 14 | 0 | 0 | 23 (96%) |
| control | 6 | 0 | 5 | 1 | 0 | 0 | 0 | 0 | 5 (83%) |

### The queue after the VLM filter (Track 1)

| Queue | Items / h before → after | Real items kept | False items dropped | Unlabelled kept | Events added beyond YOLO before → after |
|---|---|---|---|---|---|
| logistic regression (published) | 14.1 → 7.7 | 6/10 | 20/43 | 0/0 | 14 → 9 |
| kNN k=50, 0.6 | 6.6 → 4.0 | 7/12 | 4/10 | 2/3 | 14 → 9 |
| union | 15.9 → 8.8 | 7/12 | 21/45 | 2/3 | 14 → 9 |

### Pasted debris

| Object | Night / day | Called E (object) | Kept (A, B, E) |
|---|---|---|---|
| cardboard box | 6 | 1 | 6 |
| cone | 6 | 4 | 5 |
| rubbish bag | 6 | 4 | 6 |
| tyre | 6 | 5 | 6 |

### Every queue item

| Item | Recording | Seconds | Truth | Clips | Category | Description |
|---|---|---|---|---|---|---|
| q000 | 10th_DSCF0270 | 87–107 | real | near_foul_zone | B | In images 2–4, a vehicle is visible on the right side of the tracks, partially within the orange area, and it appears to be stationary or moving very slowly, with no significant change in its position across the frames.  |
| q001 | 10th_DSCF0302 | 113–133 | real | near_foul_zone | B | A dark-colored sedan is stopped on the right side of the tracks (inside the orange area) in images 2-4, with its headlights on, and it remains stationary throughout the sequence. Other vehicles pass by in the background, |
| q002 | 10th_DSCF0304 | 2–6 | false | moving_normal | C | In images 2–4, multiple vehicles are seen crossing the tracks, with a white car and a black SUV passing through the red and orange zones. The vehicles are in motion, not stationary, and do not remain in or next to the tr |
| q003 | 10th_DSCF0304 | 77–81 | false | moving_normal | C | In images 2–4, two vehicles are seen approaching and crossing the tracks; they are not stopped on or next to the tracks but are moving through the crossing area, with motion blur indicating movement. The orange zones are |
| q004 | 10th_DSCF0304 | 237–247 | false | near_behind_stop_line, moving_normal, moving_normal | C | In images 2–4, a silver sedan enters the orange area and drives across the tracks, followed by a white SUV. The sedan is clearly moving and not stationary, and it is not on the tracks (red area) but in the adjacent orang |
| q005 | 10th_DSCF0311 | 31–47 | false | moving_normal | B | In images 2–4, a silver SUV is parked in the orange area, very close to the tracks (red area), and remains stationary throughout the sequence. A dark-colored car passes through the crossing in image 3, but the SUV does n |
| q006 | 10th_DSCF0311 | 71–76 | false | moving_normal | C | In images 2–4, a silver SUV is seen driving across the tracks (inside the red area) in image 2, then has moved off the tracks by image 3 and 4, with no vehicle remaining in or next to the tracks in the later images. The  |
| q007 | 10th_DSCF0311 | 100–127 | false | moving_normal, moving_normal | B | In images 2–4, a silver SUV is parked in the orange area, very close to the tracks (red area), and remains stationary throughout the sequence. A white SUV appears in image 4, also near the tracks but not touching them, a |
| q008 | 10th_DSCF0311 | 327–331 | unlabelled |  | B | In images 2–4, a white SUV is parked on the right side of the road, very close to the tracks (within the orange area), and a dark grey SUV appears to be waiting or moving slowly into the same area. Both vehicles are not  |
| q009 | 10th_DSCF0311 | 346–350 | false | moving_normal | C | In images 2-4, a black SUV is seen entering and driving across the tracks (inside the red area) in image 3, then exiting the tracks in image 4. A white SUV is parked on the right side, near the tracks (in the orange area |
| q010 | 10th_DSCF0311 | 352–356 | unlabelled |  | C | A white SUV enters the orange area next to the tracks in image 2, moves into the red area (on the tracks) in image 3, and then exits the red area into the orange area in image 4, indicating it is driving through the cros |
| q011 | 10th_DSCF0311 | 390–394 | false | moving_normal | B | In images 2–4, multiple vehicles are present in the orange area adjacent to the tracks, including a van, a silver sedan, and a large SUV, all appearing to be stopped or moving slowly near the crossing. The vehicles are n |
| q012 | 10th_DSCF0311 | 403–412 | false | moving_slow_or_brief_stop, moving_normal | B | In images 2–4, a black sedan is seen in the orange area, positioned very close to the tracks (red area), and appears to be stationary or moving very slowly, while other vehicles pass by. The sedan remains in this positio |
| q013 | 10th_DSCF0311 | 555–560 | false | moving_normal | B | A dark green SUV enters the orange zone next to the tracks in image 3, appearing to be stopped or very close to the tracks, and remains in that position in subsequent images. No other vehicles are present in the red or o |
| q014 | 10th_DSCF0320 | 39–44 | false | moving_normal | B | In images 2–4, a white SUV and a black pickup truck are seen in the orange area, close to the tracks, with the SUV appearing to be stopped or moving very slowly near the tracks. The pickup truck is also present, partiall |
| q015 | 10th_DSCF0344 | 570–578 | false | moving_normal | B | In images 2-4, a red car enters the orange area next to the tracks and appears to be waiting or slowing down, while a yellow SUV and other vehicles pass through the crossing. The red car remains in the orange zone throug |
| q016 | 10th_DSCF0344 | 580–600 | false | moving_normal | B | In images 2–4, a black SUV and a white SUV are parked or stopped in the orange area adjacent to the tracks (red area), with the black SUV moving slightly forward and the white SUV appearing to be in a similar position. T |
| q017 | 10th_DSCF0348 | 270–277 | real | on_track_slow_long, near_foul_zone | C | In images 2-4, a black pickup truck and a black sedan are seen in the orange and red areas, indicating they are stopped or very close to the tracks. The black pickup truck is in the red area (on the tracks) in image 2, b |
| q018 | 10th_DSCF0348 | 411–434 | real | moving_normal, near_foul_zone | B | In images 2-4, a dark-colored SUV is parked on the right side of the road, adjacent to the railway tracks, within the orange outline area. It remains stationary throughout the sequence, with no movement observed between  |
| q019 | 10th_DSCF0348 | 449–453 | real | on_track_full | B | A blue SUV enters the orange area next to the tracks in image 3 and remains there in image 4, while a dark-colored vehicle appears in the left lane in image 4. No vehicle is on the tracks (red area). |
| q020 | 10th_DSCF0373 | 151–155 | false | moving_normal | C | In images 2–4, a dark-colored SUV is seen driving through the crossing, with its front end crossing the tracks (inside the red area) at 2 s, and then fully off the tracks (outside the red and orange areas) by 4 s. The or |
| q021 | 10th_DSCF0373 | 172–178 | false | near_behind_stop_line | B | In images 2–4, a dark-colored sedan is seen in the orange area, very close to the tracks, and appears to be stationary or moving very slowly. A silver pickup truck is also present in the orange area, partially on the tra |
| q022 | 10th_DSCF0373 | 441–445 | false | moving_normal | B | A dark-colored SUV is stopped in the orange area, very close to the railway tracks (red area), and remains stationary across images 2-4. No other vehicles are in or near the tracks. |
| q023 | 10th_DSCF0375 | 123–136 | false | moving_normal, moving_normal, moving_slow_or_brief_stop | A | In images 2-4, multiple vehicles are present in the orange and red zones, with a white van prominently occupying the red area (tracks) in image 4, indicating it is stopped on the tracks. The vehicles appear to be station |
| q024 | 10th_DSCF0375 | 381–391 | false | moving_slow_or_brief_stop | A | In images 2–4, multiple vehicles are present in the orange and red zones, with a white SUV and a silver pickup truck appearing to be stopped or very close to the tracks. The vehicles do not move significantly between the |
| q025 | 10th_DSCF0375 | 418–422 | false | moving_normal | B | In images 2–4, a dark-colored sedan is parked on the right side of the road, very close to the railway tracks, within the orange outlined area. It remains stationary throughout the sequence, with no movement observed bet |
| q026 | 10th_DSCF0375 | 436–441 | false | moving_normal | C | In images 2–4, several vehicles are present on the road adjacent to the tracks, with the orange outline indicating they are close to the tracks. These vehicles are moving through the intersection, not stopped or lingerin |
| q027 | 10th_DSCF0375 | 465–469 | false | moving_normal | A | A black pickup truck is on the tracks (inside the red area) in image 2, and it remains on the tracks in image 3, with a cardboard box in its bed. In image 4, the truck is no longer on the tracks, having moved off to the  |
| q028 | 10th_DSCF0375 | 478–482 | false | moving_normal | B | A white SUV is seen in the orange area, positioned very close to the railway tracks (red outline) in images 2, 3, and 4, appearing to be stopped or waiting. It remains in the same position across the three frames, with n |
| q029 | 10th_DSCF0375 | 484–489 | false | near_behind_stop_line | B | In images 2–4, a black car is parked on the right side of the tracks (inside the orange area) and remains stationary. A white SUV and a silver sedan appear in the background, moving across the intersection, while a dark  |
| q030 | 10th_DSCF0375 | 493–500 | false | near_behind_stop_line, moving_normal | C | In images 2–4, a black sedan enters the orange area and drives across the tracks (red area) at 2s, then exits the tracks at 4s, while a silver sedan appears and drives through the tracks at 4s. The black sedan is not sto |
| q031 | 10th_DSCF0390 | 6–11 | false | moving_normal | B | A dark-colored pickup truck enters the crossing from the right, moving into the orange-highlighted area next to the tracks (red area) in images 2-4, and appears to be stopped or slowing down near the tracks. It does not  |
| q032 | 10th_DSCF0390 | 225–231 | real | near_foul_zone | C | In images 2–4, a black sedan is seen entering and then driving across the red and orange outlined area, which marks the tracks and adjacent zone. The vehicle moves from right to left across the tracks, indicating it is n |
| q033 | bicentennial_DSCF0009 | 472–476 | real | near_exit_side | C | In images 2-4, multiple vehicles are present in or near the red and orange areas: a red SUV, a black SUV, and a white sedan are seen driving through or past the crossing, with no vehicle remaining stationary in or next t |
| q034 | bicentennial_DSCF0015 | 120–124 | false | moving_normal | B | In images 2-4, a red SUV is seen in the orange area, positioned very close to the tracks, and it appears to be stationary or moving very slowly. A black pickup truck is also in the orange area in image 2, and a red car a |
| q035 | bicentennial_DSCF0015 | 181–185 | false | moving_normal | C | In images 2-4, a white pickup truck is seen driving through the crossing, moving from right to left across the red and orange outlined areas. The orange outline appears to be a dynamic zone that shifts with the truck’s p |
| q036 | bicentennial_DSCF0015 | 206–216 | false | moving_normal | C | In images 2-4, a dark-colored SUV enters the crossing from the left, moving across the tracks (inside the red area) and then proceeds through the crossing. The orange area, which marks the space adjacent to the tracks, i |
| q037 | bicentennial_DSCF0015 | 218–222 | false | moving_normal | C | A dark-colored taxi cab enters the frame from the left and moves across the tracks in images 2-4, appearing to be in or very close to the red and orange outlined areas. It is not stopped but is moving through the crossin |
| q038 | bicentennial_DSCF0015 | 249–254 | false | moving_normal | C | In images 2-4, vehicles are seen driving through the crossing area, with no vehicle remaining in or immediately adjacent to the red tracks or orange warning zones. The orange outlines appear only when vehicles are in clo |
| q039 | bicentennial_DSCF0015 | 359–364 | false | moving_normal | C | In images 2-4, a black sedan enters the crossing from the left, moving into the orange area next to the tracks, and then proceeds to drive past the tracks. A black SUV appears in the bottom right, also moving past the tr |
| q040 | bicentennial_DSCF0022 | 193–199 | false | moving_normal | B | In images 2–4, a white SUV is seen in the red and orange areas, appearing to be stopped or very close to the tracks, and it remains in this position across the frames. A black pickup truck is also visible in the red area |
| q041 | bicentennial_DSCF0022 | 201–206 | false | moving_normal, moving_normal | A | A yellow truck is in the red area (on the tracks) in image 2, and a silver SUV is in the orange area (next to the tracks) in images 3 and 4. The truck appears to be stopped on the tracks, while the SUV is parked next to  |
| q042 | bicentennial_DSCF0022 | 337–343 | false | moving_slow_or_brief_stop | C | In images 2-4, vehicles are seen driving through or past the crossing, with no vehicle remaining in or immediately adjacent to the red tracks or orange warning zones. The orange outlines appear only when a vehicle is clo |
| q043 | bicentennial_DSCF0022 | 454–458 | false | moving_normal | B | In images 2-4, a silver SUV appears in the orange area next to the tracks at 2 s, a brown SUV appears in the orange area at 3 s, and a white pickup truck appears in the orange area at 4 s. These vehicles are not on the t |
| q044 | bicentennial_DSCF0053 | -0–5 | false | moving_normal | C | In images 2-4, multiple vehicles are present in the red and orange areas, including a black SUV, a red car, and a white SUV, all of which are positioned close to or directly on the tracks. These vehicles are seen moving  |
| q045 | bicentennial_DSCF0053 | 354–359 | false | moving_normal | C | In images 2–4, multiple vehicles are present in the red and orange areas, including a grey sedan, a white SUV, a black sedan, and a red SUV, all of which are moving through or past the crossing. The vehicles are not stat |
| q046 | bicentennial_DSCF0053 | 430–434 | false | moving_normal | C | In images 2-4, several vehicles are present on the road adjacent to the tracks, with the orange outline indicating they are too close to the tracks. These vehicles are moving through the intersection, not stationary, and |
| q047 | bicentennial_DSCF0053 | 454–459 | false | moving_normal | C | In images 2-4, vehicles are present in the orange and red areas, including a white pickup truck and a silver SUV, which appear to be waiting or moving slowly near the tracks. The vehicles are not on the tracks (red area) |
| q048 | bicentennial_DSCF0064 | 486–490 | false | moving_normal | C | In images 2–4, vehicles are seen moving through the crossing, with a white pickup truck entering from the left and a dark sedan exiting to the right, indicating normal traffic flow. No object remains stationary in or nex |
| q049 | bicentennial_DSCF0064 | 500–506 | false | moving_normal | C | In images 2–4, a vehicle enters the orange area next to the tracks and moves across the crossing, passing through the red zone. The vehicle is not stationary and is clearly in motion, indicating it is driving through or  |
| q050 | bicentennial_DSCF0064 | 509–517 | false | moving_normal | C | In images 2–4, a vehicle is visible on the road to the right of the tracks, moving across the intersection. The red and orange outlines are static, and no vehicle is present inside the red or orange areas. The vehicle is |
| q051 | bicentennial_DSCF0066 | 339–352 | real | near_foul_zone, near_foul_zone | B | In images 2–4, a white vehicle is visible in the foreground, partially overlapping the orange area, and appears to be stationary or moving very slowly, not crossing the tracks. A dark vehicle passes through the crossing  |
| q052 | bicentennial_DSCF0066 | 372–380 | real | on_track_slow_long | C | In images 2–4, a black vehicle enters the frame from the bottom left and moves across the crossing, passing through the red and orange zones. The vehicle is not stopped or stationary; it is in motion, crossing the tracks |
| q053 | bicentennial_DSCF0066 | 441–448 | real | near_foul_zone | C | In images 2–4, a vehicle (a white car) enters the frame from the bottom left and moves across the crossing, passing through the orange and red zones. The vehicle is not stopped or lingering; it is in motion, crossing the |
| q054 | bicentennial_DSCF0066 | 475–518 | real | near_foul_zone, near_foul_zone, moving_normal | B | In images 2–4, a vehicle is visible in the bottom-left corner, partially within the orange area, suggesting it is stopped or very close to the tracks. The vehicle remains in the same position across the images, indicatin |
| q055 | bicentennial_DSCF0350 | 45–51 | false | moving_normal | B | In images 2-4, a white sedan enters the orange zone (adjacent to the tracks) and appears to be stopped or very close to the tracks, while an orange bus and a black sedan pass by. A white Jeep appears in the orange zone i |
| q056 | bicentennial_DSCF0350 | 535–542 | false | moving_normal | B | In images 2–4, a silver vehicle enters the frame from the left and is seen partially within the orange area, which marks the zone adjacent to the tracks. It appears to be stopped or waiting very close to the tracks, and  |
| q057 | bicentennial_DSCF0384 | 29–39 | false | moving_normal, moving_normal | B | In images 2-4, a white car with a bicycle rack is seen in the orange area, positioned very close to the tracks, and it appears to be stationary or moving very slowly. A dark SUV is also present in the orange area in imag |
| q058 | bicentennial_DSCF0385 | 403–418 | real | near_foul_zone, near_foul_zone | B | In images 2-4, a red vehicle is parked on the left side of the frame, partially within the orange area, and remains stationary. No other vehicles are in or next to the red tracks area; vehicles are moving through the cro |
| q059 | bicentennial_DSCF0385 | 420–434 | unlabelled |  | B | In images 2-4, a white SUV and a red car are seen in the orange area, close to the tracks, and appear to be stationary or moving very slowly, with no vehicle on the tracks (red area). The orange outline is present in all |

## Qwen3-VL-8B, full precision on a Colab L4, one 2x2 collage (same 3 frames) (90 items, median 6 s per item)

### Categories by truth

| Truth | n | A | B | C | D | E | F | none | Kept (A, B, E) |
|---|---|---|---|---|---|---|---|---|---|
| real | 12 | 1 | 3 | 5 | 2 | 0 | 1 | 0 | 4 (33%) |
| false | 45 | 0 | 5 | 39 | 0 | 0 | 1 | 0 | 5 (11%) |
| unlabelled | 3 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 1 (33%) |
| debris | 24 | 0 | 2 | 9 | 0 | 11 | 2 | 0 | 13 (54%) |
| control | 6 | 0 | 2 | 4 | 0 | 0 | 0 | 0 | 2 (33%) |

### The queue after the VLM filter (Track 1)

| Queue | Items / h before → after | Real items kept | False items dropped | Unlabelled kept | Events added beyond YOLO before → after |
|---|---|---|---|---|---|
| logistic regression (published) | 14.1 → 2.4 | 4/10 | 38/43 | 0/0 | 14 → 4 |
| kNN k=50, 0.6 | 6.6 → 1.9 | 4/12 | 8/10 | 1/3 | 14 → 4 |
| union | 15.9 → 2.7 | 4/12 | 40/45 | 1/3 | 14 → 4 |

### Pasted debris

| Object | Night / day | Called E (object) | Kept (A, B, E) |
|---|---|---|---|
| cardboard box | 6 | 0 | 1 |
| cone | 6 | 2 | 3 |
| rubbish bag | 6 | 6 | 6 |
| tyre | 6 | 3 | 3 |

### Every queue item

| Item | Recording | Seconds | Truth | Clips | Category | Description |
|---|---|---|---|---|---|---|
| q000 | 10th_DSCF0270 | 87–107 | real | near_foul_zone | B | In the timed pictures, a car is visible entering and stopping in the orange area adjacent to the red tracks, remaining there from t=0.0s to t=12.0s. It does not enter the red area but is positioned dangerously close to t |
| q001 | 10th_DSCF0302 | 113–133 | real | near_foul_zone | B | In all timed pictures, a dark sedan is visible driving across the crossing, positioned within the orange area adjacent to the red tracks, moving from right to left. It is not stopped on the tracks (red area) but is clear |
| q002 | 10th_DSCF0304 | 2–6 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or past the crossing, with no vehicle remaining stopped inside the red tracks or within the orange safety zones. The red tracks remain empty throughout, and the ora |
| q003 | 10th_DSCF0304 | 77–81 | false | moving_normal | C | In the timed pictures, vehicles are seen moving across the crossing, entering and exiting the orange and red zones. At t=0.0s, a car enters the orange zone; by t=1.2s and t=2.4s, it has moved through the crossing and is  |
| q004 | 10th_DSCF0304 | 237–247 | false | near_behind_stop_line, moving_normal, moving_normal | C | In the timed pictures, a dark SUV enters the orange area adjacent to the red tracks at t=0.0s, moves across the crossing into the red area by t=3.0s, and continues past the tracks by t=6.0s. The vehicle is clearly moving |
| q005 | 10th_DSCF0311 | 31–47 | false | moving_normal | B | In the timed pictures, a silver SUV is visible stopped right next to the tracks, within the orange area, and remains in that position across all frames. The red area (tracks) is empty throughout. No other objects are pre |
| q006 | 10th_DSCF0311 | 71–76 | false | moving_normal | B | In the timed pictures, a silver SUV is seen entering and stopping within the orange area adjacent to the red tracks at t=0.0s, then remains stationary in that position through t=1.5s and t=3.0s, clearly not on the tracks |
| q007 | 10th_DSCF0311 | 100–127 | false | moving_normal, moving_normal | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles positioned within or very near the orange areas adjacent to the red tracks. The vehicles move across the scene from one pic |
| q008 | 10th_DSCF0311 | 327–331 | unlabelled |  | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles positioned within the orange areas adjacent to the tracks at t=0.0s and t=2.4s, but none are stopped inside the red area. T |
| q009 | 10th_DSCF0311 | 346–350 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles entering the orange zones adjacent to the tracks but none stopping inside the red track area. The vehicles move from one pi |
| q010 | 10th_DSCF0311 | 352–356 | unlabelled |  | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles positioned within or very near the orange areas adjacent to the red tracks. The vehicles move across the scene from one pic |
| q011 | 10th_DSCF0311 | 390–394 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles positioned within or very near the orange areas adjacent to the red tracks. The vehicles move from one frame to the next, i |
| q012 | 10th_DSCF0311 | 403–412 | false | moving_slow_or_brief_stop, moving_normal | C | In the timed pictures, vehicles are seen crossing or approaching the tracks, with some vehicles positioned within or very near the orange areas adjacent to the red tracks. The vehicles move across the scene from left to  |
| q013 | 10th_DSCF0311 | 555–560 | false | moving_normal | C | In the timed pictures, a dark green SUV is seen crossing the tracks, entering the red area at t=1.5s and exiting by t=3.0s. The orange areas remain empty of vehicles throughout. The SUV moves across the crossing and is n |
| q014 | 10th_DSCF0320 | 39–44 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or near the crossing, with some entering the orange zones adjacent to the tracks but none remaining stopped inside the red area or within the orange zones for the d |
| q015 | 10th_DSCF0344 | 570–578 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some stopping in the orange area adjacent to the tracks at t=2.4s and t=4.8s, but none are inside the red area (on the tracks). The vehic |
| q016 | 10th_DSCF0344 | 580–600 | false | moving_normal | C | In the EMPTY picture, the crossing is clear. At t=0.0s, a black SUV enters the orange zone on the right. By t=6.0s, the same SUV is crossing the tracks, partially in the red area. At t=12.0s, the SUV has cleared the trac |
| q017 | 10th_DSCF0348 | 270–277 | real | on_track_slow_long, near_foul_zone | C | In the timed pictures, vehicles are seen crossing or stopping near the tracks. At t=0.0s, a black pickup and a black sedan are in the orange area next to the tracks. By t=2.1s, a black pickup is in the orange area, and a |
| q018 | 10th_DSCF0348 | 411–434 | real | moving_normal, near_foul_zone | B | In all timed pictures, a black SUV is present, positioned in the orange area adjacent to the red tracks, and it remains stationary throughout the sequence. The vehicle does not enter the red area (on the tracks) but stay |
| q019 | 10th_DSCF0348 | 449–453 | real | on_track_full | D | In the timed pictures, a blue SUV enters from the right and moves across the crossing, passing through the orange area adjacent to the red tracks. It does not stop on or directly next to the tracks. The vehicle is clearl |
| q020 | 10th_DSCF0373 | 151–155 | false | moving_normal | C | In the timed pictures, vehicles are seen crossing the tracks, moving from left to right. At t=0.0s, a dark SUV enters the red area and crosses it. By t=1.2s and t=2.4s, the SUV has moved past the tracks and is no longer  |
| q021 | 10th_DSCF0373 | 172–178 | false | near_behind_stop_line | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles positioned within the orange areas adjacent to the red tracks. The vehicles move across the scene from left to right, and n |
| q022 | 10th_DSCF0373 | 441–445 | false | moving_normal | C | In the timed pictures, a dark SUV is seen entering and crossing the orange area adjacent to the red tracks, moving from left to right across the frame between t=0.0s and t=2.4s. It does not stop on or within the red trac |
| q023 | 10th_DSCF0375 | 123–136 | false | moving_normal, moving_normal, moving_slow_or_brief_stop | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles positioned within or very near the orange areas adjacent to the red tracks. The vehicles move through the scene from one pi |
| q024 | 10th_DSCF0375 | 381–391 | false | moving_slow_or_brief_stop | C | In the timed pictures, vehicles are seen crossing or stopping near the tracks. At t=0.0s, a white SUV is stopped very close to the tracks (within the orange area). At t=3.0s, a silver pickup truck is stopped in the orang |
| q025 | 10th_DSCF0375 | 418–422 | false | moving_normal | C | In all timed pictures, the red railway tracks are clear of any vehicle, but cars are visible in the orange zones adjacent to the tracks, particularly on the right side. These cars are moving forward and progressively get |
| q026 | 10th_DSCF0375 | 436–441 | false | moving_normal | C | In all timed pictures, vehicles are seen approaching or passing the crossing, with some vehicles positioned very close to the tracks (within the orange areas) at t=0.0s and t=1.5s, but none are stopped inside the red are |
| q027 | 10th_DSCF0375 | 465–469 | false | moving_normal | C | In the timed pictures, a black pickup truck is seen entering and stopping across the red railway tracks area (inside the red outline) at t=0.0s, then partially exits by t=1.2s and is fully off the tracks by t=2.4s. The t |
| q028 | 10th_DSCF0375 | 478–482 | false | moving_normal | C | In the timed pictures, a white SUV is seen entering and stopping within the red railway track area at t=0.0s, then moves partially out of the red area by t=1.2s and is fully off the tracks by t=2.4s, while a black car re |
| q029 | 10th_DSCF0375 | 484–489 | false | near_behind_stop_line | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with a black car entering the orange zone at 1.5s and a pickup truck crossing the red zone at 3.0s. No vehicle remains stopped on or next to t |
| q030 | 10th_DSCF0375 | 493–500 | false | near_behind_stop_line, moving_normal | B | In the timed pictures, a dark-colored sedan is seen entering and crossing the orange zone adjacent to the red tracks, moving from right to left across the frames. It is not stopped on the tracks (red area) but is positio |
| q031 | 10th_DSCF0390 | 6–11 | false | moving_normal | C | A dark pickup truck enters the scene at t=0.0s, positioned just outside the red track area but within the orange warning zone adjacent to the tracks. It moves forward across the crossing between t=0.0s and t=3.0s, remain |
| q032 | 10th_DSCF0390 | 225–231 | real | near_foul_zone | A | In the timed pictures, vehicles are seen approaching and crossing the tracks. At t=0.0s, no vehicles are on the crossing. At t=1.8s, a black car enters the orange zone next to the tracks. By t=3.6s, the black car has cro |
| q033 | bicentennial_DSCF0009 | 472–476 | real | near_exit_side | C | In the timed pictures, vehicles are seen driving through or past the crossing, with no vehicle remaining stopped inside the red tracks or in the orange danger zones adjacent to them. The red and orange areas are consiste |
| q034 | bicentennial_DSCF0015 | 120–124 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and passing through the crossing, with some vehicles briefly entering the orange areas adjacent to the tracks but never stopping inside the red track area. The vehicle |
| q035 | bicentennial_DSCF0015 | 181–185 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and passing through the crossing, with no vehicle ever stopping inside the red tracks area or lingering in the orange buffer zone. The red tracks remain clear througho |
| q036 | bicentennial_DSCF0015 | 206–216 | false | moving_normal | C | In the timed pictures, a dark SUV enters the crossing and moves across the tracks, passing through the red and orange zones. It is not stopped or waiting; it proceeds through the crossing and exits the frame by 6.0 s. Th |
| q037 | bicentennial_DSCF0015 | 218–222 | false | moving_normal | C | In the timed pictures, a dark sedan enters the crossing and moves across the red tracks area (0.0 s to 1.2 s), then exits. A taxi then enters and moves across the crossing, passing through the orange areas adjacent to th |
| q038 | bicentennial_DSCF0015 | 249–254 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles entering the orange areas adjacent to the red tracks, but none are stopped inside the red area. The vehicles move from one  |
| q039 | bicentennial_DSCF0015 | 359–364 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or near the crossing; none are stopped inside the red tracks area. A black sedan enters the orange zone at t=1.5s and exits by t=3.0s, while other vehicles pass thr |
| q040 | bicentennial_DSCF0022 | 193–199 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or near the crossing; none are stopped inside the red (track) area or stuck in the orange (danger zone) area. The red and orange zones remain static, and vehicles p |
| q041 | bicentennial_DSCF0022 | 201–206 | false | moving_normal, moving_normal | B | In the timed pictures, a silver SUV enters the crossing and moves from the right side into the orange area adjacent to the tracks, then proceeds to stop fully within the orange area by 3.0 s. The vehicle does not enter t |
| q042 | bicentennial_DSCF0022 | 337–343 | false | moving_slow_or_brief_stop | C | In the timed pictures, vehicles are seen moving across the crossing, with some passing very close to the tracks (within the orange areas) but none are stopped inside the red tracks area. The orange zones highlight areas  |
| q043 | bicentennial_DSCF0022 | 454–458 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some vehicles positioned in or very near the orange and red zones. The vehicles move from one picture to the next, indicating active traf |
| q044 | bicentennial_DSCF0053 | -0–5 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and passing through the crossing, with some vehicles positioned very close to or within the orange and red zones near the tracks, but none remain stationary inside the |
| q045 | bicentennial_DSCF0053 | 354–359 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or near the crossing, with some passing through the orange zones adjacent to the red tracks, but none are stopped inside the red area or lingering in the orange zon |
| q046 | bicentennial_DSCF0053 | 430–434 | false | moving_normal | C | In all timed pictures, vehicles are seen approaching or passing the crossing, with none stopped inside the red tracks area. Some vehicles are close to the tracks (within orange areas) at t=0.0s and t=2.4s, but they are m |
| q047 | bicentennial_DSCF0053 | 454–459 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, with some momentarily entering the orange areas adjacent to the red tracks, but none are stopped inside the red area or lingering in the orang |
| q048 | bicentennial_DSCF0064 | 486–490 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or past the crossing, with no vehicle remaining stationary inside the red or orange areas. The red lines mark the tracks, and the orange lines mark the buffer zones |
| q049 | bicentennial_DSCF0064 | 500–506 | false | moving_normal | C | In the timed pictures, a vehicle enters the scene from the right, moving across the crossing. At t=0.0s, it is just entering; at t=1.8s, it is approaching the tracks; at t=3.6s, it is crossing the tracks and partially wi |
| q050 | bicentennial_DSCF0064 | 509–517 | false | moving_normal | F | In all timed pictures, the red railway tracks are clear of any vehicle, and the orange areas adjacent to the tracks also show no vehicle presence. Vehicles are seen driving through the crossing in the background, but non |
| q051 | bicentennial_DSCF0066 | 339–352 | real | near_foul_zone, near_foul_zone | C | In the EMPTY picture, the crossing is clear. At t=0.0s, a vehicle enters the frame and is partially on the tracks (red area). By t=3.9s, the vehicle has moved forward, now fully off the tracks but still very close, withi |
| q052 | bicentennial_DSCF0066 | 372–380 | real | on_track_slow_long | C | In the timed pictures, vehicles are seen moving through or near the crossing; none are stopped inside the red or orange areas. A dark car enters from the bottom left at t=2.4s and moves across the frame, while other vehi |
| q053 | bicentennial_DSCF0066 | 441–448 | real | near_foul_zone | C | In the timed pictures, vehicles are seen approaching and passing through the crossing, with no vehicle remaining stationary inside the red (tracks) or orange (danger zone) areas. The red tracks are consistently outlined, |
| q054 | bicentennial_DSCF0066 | 475–518 | real | near_foul_zone, near_foul_zone, moving_normal | F | In all timed pictures, the red railway tracks are clear of any vehicle, and the orange areas adjacent to the tracks also show no vehicle presence. The only moving elements are cars passing in the background or partially  |
| q055 | bicentennial_DSCF0350 | 45–51 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or near the crossing: at t=0.0s, a white car and an orange bus are near the tracks; at t=1.8s, a white car and a black car are crossing; at t=3.6s, a white SUV is c |
| q056 | bicentennial_DSCF0350 | 535–542 | false | moving_normal | C | In the timed pictures, vehicles are seen approaching and crossing the tracks, moving from left to right. At t=0.0s, a white SUV enters the orange zone next to the tracks. By t=2.1s, it has moved further right and is now  |
| q057 | bicentennial_DSCF0384 | 29–39 | false | moving_normal, moving_normal | B | In the timed pictures, vehicles progressively approach and occupy the area near the tracks. At t=0.0s, a red car is visible far away. By t=3.0s, a black pickup truck is approaching the crossing. At t=6.0s, the black pick |
| q058 | bicentennial_DSCF0385 | 403–418 | real | near_foul_zone, near_foul_zone | D | In all timed pictures, the red railway tracks are clear of any vehicle, but vehicles are seen entering or passing through the orange zones adjacent to the tracks. A red vehicle is partially visible in the bottom-left cor |
| q059 | bicentennial_DSCF0385 | 420–434 | unlabelled |  | B | In all timed pictures, the red railway tracks are clear of any vehicle, but vehicles are seen moving through or near the orange zones adjacent to the tracks. A red car is partially visible in the bottom-left corner of ea |

## Qwen3-VL-8B, full precision on a Colab L4, one 3x3 collage (8 frames) (90 items, median 6 s per item)

### Categories by truth

| Truth | n | A | B | C | D | E | F | none | Kept (A, B, E) |
|---|---|---|---|---|---|---|---|---|---|
| real | 12 | 0 | 1 | 11 | 0 | 0 | 0 | 0 | 1 (8%) |
| false | 45 | 0 | 4 | 41 | 0 | 0 | 0 | 0 | 4 (9%) |
| unlabelled | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 (0%) |
| debris | 24 | 0 | 1 | 10 | 2 | 8 | 3 | 0 | 9 (38%) |
| control | 6 | 0 | 0 | 5 | 0 | 0 | 1 | 0 | 0 (0%) |

### The queue after the VLM filter (Track 1)

| Queue | Items / h before → after | Real items kept | False items dropped | Unlabelled kept | Events added beyond YOLO before → after |
|---|---|---|---|---|---|
| logistic regression (published) | 14.1 → 1.3 | 1/10 | 39/43 | 0/0 | 14 → 1 |
| kNN k=50, 0.6 | 6.6 → 0.8 | 1/12 | 8/10 | 0/3 | 14 → 1 |
| union | 15.9 → 1.3 | 1/12 | 41/45 | 0/3 | 14 → 1 |

### Pasted debris

| Object | Night / day | Called E (object) | Kept (A, B, E) |
|---|---|---|---|
| cardboard box | 6 | 0 | 0 |
| cone | 6 | 2 | 2 |
| rubbish bag | 6 | 4 | 5 |
| tyre | 6 | 2 | 2 |

### Every queue item

| Item | Recording | Seconds | Truth | Clips | Category | Description |
|---|---|---|---|---|---|---|
| q000 | 10th_DSCF0270 | 87–107 | real | near_foul_zone | C | In the timed pictures, a vehicle enters the crossing area and moves across the tracks, passing through the orange zone and then the red zone, before exiting the frame. The vehicle is not stopped or lingering; it moves co |
| q001 | 10th_DSCF0302 | 113–133 | real | near_foul_zone | C | In all timed pictures, a dark sedan is seen crossing the tracks, moving from right to left, and is consistently positioned within the red (track) area or just outside it in the orange zone. The vehicle is in motion and d |
| q002 | 10th_DSCF0304 | 2–6 | false | moving_normal | C | The red and orange outlined areas show railway tracks and adjacent zones. In the timed pictures, multiple vehicles (cars and SUVs) are seen driving through or very close to the tracks, entering and exiting the orange zon |
| q003 | 10th_DSCF0304 | 77–81 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or past the crossing, entering and exiting the orange and red zones. No vehicle remains stopped inside the red area or within the orange zone adjacent to the tracks |
| q004 | 10th_DSCF0304 | 237–247 | false | near_behind_stop_line, moving_normal, moving_normal | C | The red and orange outlined areas show railway tracks and adjacent zones. In the timed pictures, vehicles are seen approaching, crossing, or passing through these areas, with no vehicle remaining stationary inside the re |
| q005 | 10th_DSCF0311 | 31–47 | false | moving_normal | B | In all timed pictures, a silver SUV is parked or stopped on the right side of the crossing, positioned within the orange area adjacent to the red tracks. It remains stationary throughout the sequence, with no other vehic |
| q006 | 10th_DSCF0311 | 71–76 | false | moving_normal | B | A silver SUV enters the crossing from the right, moving across the red railway tracks and into the orange safety zone adjacent to them. It is clearly visible in frames t=0.0s through t=2.5s, then begins to exit the frame |
| q007 | 10th_DSCF0311 | 100–127 | false | moving_normal, moving_normal | C | The red area outlines the railway tracks, which remain empty throughout all timed pictures. The orange areas mark the buffer zones adjacent to the tracks; vehicles enter and pass through these zones but never stop inside |
| q008 | 10th_DSCF0311 | 327–331 | unlabelled |  | C | The red area outlines the railway tracks, which remain empty throughout all frames. The orange areas mark the buffer zones adjacent to the tracks; vehicles are seen driving through these zones but never stop inside them. |
| q009 | 10th_DSCF0311 | 346–350 | false | moving_normal | C | In the timed pictures, a black SUV enters the crossing and moves across the red and orange zones, passing through the tracks and exiting the frame. The vehicle is not stopped or waiting; it is actively driving through. T |
| q010 | 10th_DSCF0311 | 352–356 | unlabelled |  | C | A white SUV enters the crossing and moves across the red and orange zones, fully crossing the tracks by t=2.5s and exiting by t=3.5s. No vehicle remains on or next to the tracks in any subsequent frame. The orange areas  |
| q011 | 10th_DSCF0311 | 390–394 | false | moving_normal | C | The red and orange areas outline the railway tracks and the adjacent danger zones. In the timed pictures, multiple vehicles pass through or near these zones, with no vehicle remaining stopped inside the red area or stuck |
| q012 | 10th_DSCF0311 | 403–412 | false | moving_slow_or_brief_stop, moving_normal | C | In all timed pictures, vehicles are seen crossing or passing through the railway crossing, with some vehicles entering or occupying the orange areas adjacent to the tracks, but none are stopped inside the red track area. |
| q013 | 10th_DSCF0311 | 555–560 | false | moving_normal | C | A dark green SUV enters the crossing from the left, moving across the red railway tracks and through the orange warning zones adjacent to them between t=1.3s and t=2.5s. It completely clears the crossing by t=3.1s and is |
| q014 | 10th_DSCF0320 | 39–44 | false | moving_normal | C | The red area (tracks) is empty in all frames except for brief moments when vehicles pass over it. The orange areas (buffer zones next to tracks) are occupied by vehicles at various times: a white SUV enters and crosses t |
| q015 | 10th_DSCF0344 | 570–578 | false | moving_normal | C | The red area (tracks) is empty in all frames. The orange areas (buffer zones next to tracks) are occupied by vehicles in frames t=1.0s to t=7.0s, with a black SUV parked in the orange zone at t=1.0s and a red car enterin |
| q016 | 10th_DSCF0344 | 580–600 | false | moving_normal | C | The red area outlines the railway tracks, which remain empty throughout all timed pictures. The orange areas mark the buffer zones adjacent to the tracks; vehicles are seen entering and exiting these zones over time, mov |
| q017 | 10th_DSCF0348 | 270–277 | real | on_track_slow_long, near_foul_zone | C | In the timed pictures, vehicles are seen approaching, crossing, or passing through the railway crossing, with some vehicles entering or occupying the orange areas adjacent to the tracks, and others crossing the red track |
| q018 | 10th_DSCF0348 | 411–434 | real | moving_normal, near_foul_zone | B | A black SUV is seen entering the crossing and stopping in the orange area adjacent to the red tracks, remaining stationary throughout the sequence. It does not enter the red area (on the tracks) but stays close enough to |
| q019 | 10th_DSCF0348 | 449–453 | real | on_track_full | C | A blue SUV enters the crossing from the right, moving across the tracks and into the orange area adjacent to the red tracks. It progresses from being partially visible at t=1.5s to fully crossing by t=3.5s, with no vehic |
| q020 | 10th_DSCF0373 | 151–155 | false | moving_normal | C | In the timed pictures, various vehicles drive through or across the crossing, entering and exiting the red and orange zones. No vehicle remains stopped inside the red area or within the orange area adjacent to the tracks |
| q021 | 10th_DSCF0373 | 172–178 | false | near_behind_stop_line | C | In the timed pictures, vehicles are seen driving through or stopping near the crossing, with some vehicles entering the orange zones adjacent to the tracks, but none are stopped inside the red track area. The vehicles mo |
| q022 | 10th_DSCF0373 | 441–445 | false | moving_normal | C | In the timed pictures, a dark SUV is seen progressively moving into and across the orange area adjacent to the red tracks, then fully crossing the tracks and exiting the frame by t=3.5s. It does not remain stopped on or  |
| q023 | 10th_DSCF0375 | 123–136 | false | moving_normal, moving_normal, moving_slow_or_brief_stop | C | In the timed pictures, various vehicles pass through or near the crossing, with some briefly entering the orange areas adjacent to the tracks, but none remain stopped inside the red area or within the orange zone for the |
| q024 | 10th_DSCF0375 | 381–391 | false | moving_slow_or_brief_stop | C | The red and orange areas outline the railway tracks and the adjacent hazardous zone. In the timed pictures, vehicles frequently pass through or stop near these areas, but none remain stopped inside the red area or within |
| q025 | 10th_DSCF0375 | 418–422 | false | moving_normal | C | In all timed pictures, vehicles are seen approaching or passing the crossing, with some stopping in or very near the orange areas adjacent to the red tracks. No vehicle remains stopped inside the red area or within the o |
| q026 | 10th_DSCF0375 | 436–441 | false | moving_normal | C | The red area outlines the railway tracks, which remain empty throughout all timed pictures. The orange areas mark the buffer zones adjacent to the tracks; vehicles are seen driving through these zones but never stop insi |
| q027 | 10th_DSCF0375 | 465–469 | false | moving_normal | C | A black pickup truck enters the crossing and moves across the red railway tracks area, passing through the orange warning zones adjacent to the tracks. It is fully visible in frames t=0.0s to t=1.5s, then exits the frame |
| q028 | 10th_DSCF0375 | 478–482 | false | moving_normal | B | A white SUV enters the crossing and moves across the red railway tracks area between t=0.0s and t=2.0s, then exits the frame by t=3.5s. A black car is parked or stopped on the right side of the tracks, within the orange  |
| q029 | 10th_DSCF0375 | 484–489 | false | near_behind_stop_line | C | The red area (railway tracks) is consistently empty of vehicles in all timed pictures. The orange areas (buffer zones next to the tracks) are also empty of vehicles at all times. However, vehicles are seen driving throug |
| q030 | 10th_DSCF0375 | 493–500 | false | near_behind_stop_line, moving_normal | C | In the timed pictures, vehicles are seen driving across or near the crossing, with some entering the orange warning zones adjacent to the tracks, but none are stopped inside the red track area. The vehicles move through  |
| q031 | 10th_DSCF0390 | 6–11 | false | moving_normal | B | A dark pickup truck enters the scene from the right and moves across the crossing, passing through the orange areas adjacent to the red tracks, and eventually exits the frame. The truck is never inside the red area (on t |
| q032 | 10th_DSCF0390 | 225–231 | real | near_foul_zone | C | A black sedan enters the crossing and moves across the tracks, passing through the red area (tracks) and then into the orange area (danger zone adjacent to tracks) between t=1.5s and t=5.2s. It is not stopped but continu |
| q033 | bicentennial_DSCF0009 | 472–476 | real | near_exit_side | C | In all timed pictures, vehicles are seen moving across or near the crossing, with some passing through the orange zones adjacent to the red tracks, but none are stopped inside the red area or lingering in the orange zone |
| q034 | bicentennial_DSCF0015 | 120–124 | false | moving_normal | C | In the timed pictures, various vehicles pass through or near the crossing, with some briefly entering the orange warning zones adjacent to the red tracks, but none remain stopped inside the red area or linger in the oran |
| q035 | bicentennial_DSCF0015 | 181–185 | false | moving_normal | C | The red and orange areas outline the railway tracks and adjacent buffer zones. In the timed pictures, vehicles are seen moving through or past these areas, with no vehicle remaining stopped inside the red or orange zones |
| q036 | bicentennial_DSCF0015 | 206–216 | false | moving_normal | C | The red and orange areas outline the railway tracks and adjacent danger zones. In the timed pictures, vehicles are seen driving through or past these areas, with no vehicle remaining stopped inside the red or orange zone |
| q037 | bicentennial_DSCF0015 | 218–222 | false | moving_normal | C | In the timed pictures, a dark-colored taxi (Ernie's Taxicab) enters the crossing from the left, moves across the tracks (which are outlined in red), and exits to the right. It passes through the orange areas adjacent to  |
| q038 | bicentennial_DSCF0015 | 249–254 | false | moving_normal | C | In all timed pictures, vehicles are seen moving through or near the crossing, with some passing very close to the tracks (within the orange area) but none are stopped inside the red area or lingering in the orange area.  |
| q039 | bicentennial_DSCF0015 | 359–364 | false | moving_normal | C | In the timed pictures, vehicles are seen moving through or past the crossing, with some vehicles entering the orange zones adjacent to the tracks but none remaining stopped inside the red area or the orange zones. The re |
| q040 | bicentennial_DSCF0022 | 193–199 | false | moving_normal | C | In all timed pictures, vehicles are seen moving across or near the crossing, with some passing through the orange zones adjacent to the red tracks, but none are stopped inside the red area or lingering in the orange zone |
| q041 | bicentennial_DSCF0022 | 201–206 | false | moving_normal, moving_normal | C | In the timed pictures, vehicles are seen moving across the crossing, with some passing through or very close to the red and orange zones, but none remain stopped inside the red area or stuck in the orange area. The red t |
| q042 | bicentennial_DSCF0022 | 337–343 | false | moving_slow_or_brief_stop | C | In the timed pictures, vehicles are seen moving through or past the crossing, with no vehicle remaining stopped inside the red (track) area or within the orange (danger zone) areas. The red and orange zones remain static |
| q043 | bicentennial_DSCF0022 | 454–458 | false | moving_normal | C | In the timed pictures, vehicles are seen driving across or very close to the crossing, with some entering the orange zones adjacent to the red tracks, but none are stopped inside the red area. The vehicles move from one  |
| q044 | bicentennial_DSCF0053 | -0–5 | false | moving_normal | C | In all timed pictures, vehicles are seen moving across or near the crossing, with some vehicles entering the orange zones adjacent to the tracks but none remaining stopped inside the red track area. The vehicles are in m |
| q045 | bicentennial_DSCF0053 | 354–359 | false | moving_normal | C | In all timed pictures, vehicles are seen moving across or near the crossing, with some passing through the orange zones adjacent to the red tracks, but none are stopped inside the red area or lingering in the orange zone |
| q046 | bicentennial_DSCF0053 | 430–434 | false | moving_normal | C | In all timed pictures, vehicles are seen moving across or near the crossing, with some passing through the orange zones adjacent to the red tracks, but none are stopped inside the red area or lingering in the orange zone |
| q047 | bicentennial_DSCF0053 | 454–459 | false | moving_normal | C | In the timed pictures, vehicles are seen driving through or past the crossing, with no vehicle ever stopping inside the red (track) area or lingering in the orange (danger zone) areas. The red and orange zones remain sta |
| q048 | bicentennial_DSCF0064 | 486–490 | false | moving_normal | C | The red and orange areas outline the railway tracks and adjacent danger zones. In the timed pictures, vehicles pass through or near these areas but none remain stopped inside the red or orange zones. The orange areas are |
| q049 | bicentennial_DSCF0064 | 500–506 | false | moving_normal | C | The red and orange outlined areas show railway tracks and adjacent zones. In the timed pictures, vehicles are seen approaching, crossing, or passing through these areas, with motion evident from their changing positions  |
| q050 | bicentennial_DSCF0064 | 509–517 | false | moving_normal | C | The red and orange areas outline the railway tracks and adjacent danger zones. In the timed pictures, vehicles are seen driving through or past the crossing, never stopping inside the red area or lingering in the orange  |
| q051 | bicentennial_DSCF0066 | 339–352 | real | near_foul_zone, near_foul_zone | C | The red and orange areas outline the railway tracks and adjacent danger zones. In the timed pictures, vehicles are seen driving through or past these areas, with no vehicle remaining stopped inside the red or orange zone |
| q052 | bicentennial_DSCF0066 | 372–380 | real | on_track_slow_long | C | In the timed pictures, a dark vehicle enters from the right, moves across the frame, and passes through the orange and red zones around the tracks, then exits the frame. The vehicle is not stopped or lingering; it moves  |
| q053 | bicentennial_DSCF0066 | 441–448 | real | near_foul_zone | C | In all timed pictures, the red and orange outlined areas show the railway tracks and adjacent zones. No vehicle is stopped on or next to the tracks; instead, vehicles are seen driving through or past the crossing, with s |
| q054 | bicentennial_DSCF0066 | 475–518 | real | near_foul_zone, near_foul_zone, moving_normal | C | The red and orange outlined areas show railway tracks and adjacent zones. In the timed pictures, vehicles are seen driving through or past these areas, never stopping inside the red zone or lingering in the orange zone.  |
| q055 | bicentennial_DSCF0350 | 45–51 | false | moving_normal | C | In the timed pictures, vehicles (cars and buses) move through or past the crossing, with no vehicle ever stopping inside the red tracks area or lingering in the orange buffer zone. The red tracks remain empty throughout, |
| q056 | bicentennial_DSCF0350 | 535–542 | false | moving_normal | C | The red and orange areas outline the railway tracks and adjacent danger zones. In the timed pictures, vehicles are seen approaching, crossing, or passing through these areas, with no vehicle remaining stopped inside the  |
| q057 | bicentennial_DSCF0384 | 29–39 | false | moving_normal, moving_normal | C | The red and orange areas outline the railway tracks and adjacent danger zones. In the timed pictures, vehicles progressively approach and cross the tracks, with some vehicles entering the orange zone or red area as they  |
| q058 | bicentennial_DSCF0385 | 403–418 | real | near_foul_zone, near_foul_zone | C | In all timed pictures, the red railway tracks are clear of any vehicle, and the orange areas adjacent to the tracks also remain free of vehicles. Vehicles are seen driving through or past the crossing, but none are stopp |
| q059 | bicentennial_DSCF0385 | 420–434 | unlabelled |  | C | The red and orange areas outline the railway tracks and adjacent buffer zones. In the timed pictures, vehicles are seen driving through or past these areas, with no vehicle remaining stopped inside the red or orange zone |

## Qwen3-VL-8B, full precision on a Colab L4, 4 separate images (90 items, median 6 s per item)

### Categories by truth

| Truth | n | A | B | C | D | E | F | none | Kept (A, B, E) |
|---|---|---|---|---|---|---|---|---|---|
| real | 12 | 2 | 4 | 6 | 0 | 0 | 0 | 0 | 6 (50%) |
| false | 45 | 3 | 13 | 29 | 0 | 0 | 0 | 0 | 16 (36%) |
| unlabelled | 3 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 1 (33%) |
| debris | 24 | 0 | 8 | 3 | 0 | 13 | 0 | 0 | 21 (88%) |
| control | 6 | 0 | 5 | 1 | 0 | 0 | 0 | 0 | 5 (83%) |

### The queue after the VLM filter (Track 1)

| Queue | Items / h before → after | Real items kept | False items dropped | Unlabelled kept | Events added beyond YOLO before → after |
|---|---|---|---|---|---|
| logistic regression (published) | 14.1 → 5.3 | 5/10 | 28/43 | 0/0 | 14 → 6 |
| kNN k=50, 0.6 | 6.6 → 3.4 | 6/12 | 4/10 | 1/3 | 14 → 6 |
| union | 15.9 → 6.1 | 6/12 | 29/45 | 1/3 | 14 → 6 |

### Pasted debris

| Object | Night / day | Called E (object) | Kept (A, B, E) |
|---|---|---|---|
| cardboard box | 6 | 2 | 5 |
| cone | 6 | 2 | 5 |
| rubbish bag | 6 | 6 | 6 |
| tyre | 6 | 3 | 5 |

### Every queue item

| Item | Recording | Seconds | Truth | Clips | Category | Description |
|---|---|---|---|---|---|---|
| q000 | 10th_DSCF0270 | 87–107 | real | near_foul_zone | B | A silver car is stopped on the right side of the crossing, positioned within the orange area adjacent to the red-tracked zone. It remains stationary in all three subsequent images (2-4), not moving or entering the red ar |
| q001 | 10th_DSCF0302 | 113–133 | real | near_foul_zone | B | In images 2-4, a dark sedan is stopped on the road immediately adjacent to the railway tracks, positioned within the orange outlined area. The vehicle remains stationary in this position across all three images. No vehic |
| q002 | 10th_DSCF0304 | 2–6 | false | moving_normal | C | In images 2-4, vehicles are seen driving through the orange areas adjacent to the red tracks, moving from right to left across the crossing. They do not stop or remain in the red or orange zones. The motion is continuous |
| q003 | 10th_DSCF0304 | 77–81 | false | moving_normal | C | In images 2-4, two vehicles (a dark sedan and a pickup truck) are seen driving across the crossing, moving from right to left. They pass through the orange areas adjacent to the tracks and briefly enter the red area (the |
| q004 | 10th_DSCF0304 | 237–247 | false | near_behind_stop_line, moving_normal, moving_normal | C | In images 2-4, a dark-colored sedan enters the orange area and crosses over the tracks, moving from right to left. It is not stopped on the tracks (red area) but is actively moving through the crossing. The vehicle is cl |
| q005 | 10th_DSCF0311 | 31–47 | false | moving_normal | B | In images 2-4, a silver SUV is stopped on the right side of the crossing, positioned within the orange area adjacent to the tracks (touching the red area). The SUV remains stationary across all three images. No vehicle i |
| q006 | 10th_DSCF0311 | 71–76 | false | moving_normal | A | In image 2, a silver SUV is stopped across the tracks, partially within the red area and fully within the orange area. In images 3 and 4, the SUV has moved slightly forward but remains stopped on the tracks, still within |
| q007 | 10th_DSCF0311 | 100–127 | false | moving_normal, moving_normal | A | In images 2-4, a silver SUV is stopped on the crossing, positioned directly over the railway tracks (inside the red area). It remains stationary across all frames, with its shadow and the vehicle itself clearly visible w |
| q008 | 10th_DSCF0311 | 327–331 | unlabelled |  | B | In images 2-4, a silver SUV is seen entering and stopping within the orange area adjacent to the red tracks, remaining stationary across the frames. No vehicle is inside the red tracks area. |
| q009 | 10th_DSCF0311 | 346–350 | false | moving_normal | B | In images 2-4, a white SUV is stopped on the right side of the crossing, partially within the orange area adjacent to the tracks. A black SUV drives across the tracks in image 3, moving through the red area. The white SU |
| q010 | 10th_DSCF0311 | 352–356 | unlabelled |  | C | In images 2-4, a white SUV is seen entering and crossing the red-outlined tracks, moving from right to left. It is initially positioned in the orange area adjacent to the tracks (image 2), then fully crosses into the red |
| q011 | 10th_DSCF0311 | 390–394 | false | moving_normal | C | In images 2-4, vehicles are seen crossing the tracks, with some positioned within the orange areas adjacent to the red tracks. The vehicles move across the crossing between the images, with no vehicle remaining stopped o |
| q012 | 10th_DSCF0311 | 403–412 | false | moving_slow_or_brief_stop, moving_normal | C | In images 2-4, vehicles are seen crossing the tracks, with some vehicles positioned within the orange areas adjacent to the red tracks, indicating they are too close. The vehicles move across the crossing between the ima |
| q013 | 10th_DSCF0311 | 555–560 | false | moving_normal | C | A dark green SUV enters the scene in image 2, moves across the crossing, and is fully within the orange area in image 3 before exiting the frame in image 4. The vehicle does not enter the red area (tracks) and remains ou |
| q014 | 10th_DSCF0320 | 39–44 | false | moving_normal | B | In images 2-4, vehicles are seen crossing or stopping very close to the tracks, with some vehicles positioned within the orange areas adjacent to the red tracks. The vehicles move between the images, indicating active tr |
| q015 | 10th_DSCF0344 | 570–578 | false | moving_normal | C | In images 2-4, a red car enters the orange area and crosses over the tracks, moving from right to left. It is not stopped on the tracks (red area) but is positioned very close to them within the orange zone. The car move |
| q016 | 10th_DSCF0344 | 580–600 | false | moving_normal | B | In images 2-4, vehicles are present in the orange areas adjacent to the tracks, and they move across the crossing. A black SUV enters the orange zone in image 2, moves across the tracks in image 3, and exits in image 4.  |
| q017 | 10th_DSCF0348 | 270–277 | real | on_track_slow_long, near_foul_zone | B | In images 2-4, vehicles are present in or very near the orange and red outlined areas. A black pickup truck is stopped in the orange area next to the tracks in image 2, then moves forward and exits the orange area by ima |
| q018 | 10th_DSCF0348 | 411–434 | real | moving_normal, near_foul_zone | B | A black SUV is stopped on the right side of the crossing, positioned within the orange area adjacent to the red tracks. It remains stationary in all three subsequent images (2-4), with no movement observed. |
| q019 | 10th_DSCF0348 | 449–453 | real | on_track_full | A | A blue Jeep is entering the crossing and stops with its front wheels on the tracks (inside the red area) in image 3 and remains there through image 4. The vehicle is also partially within the orange area in images 3 and  |
| q020 | 10th_DSCF0373 | 151–155 | false | moving_normal | C | In images 2-4, multiple vehicles are seen crossing the tracks, with some vehicles positioned within or very close to the orange areas adjacent to the red tracks. The vehicles are in motion, moving across the crossing fro |
| q021 | 10th_DSCF0373 | 172–178 | false | near_behind_stop_line | A | In images 2-4, vehicles are present in or very near the orange and red outlined areas. A silver pickup truck is stopped directly on the tracks (inside the red area) in image 2, and then moves slightly forward, remaining  |
| q022 | 10th_DSCF0373 | 441–445 | false | moving_normal | B | A dark grey SUV is stopped in the orange area, right next to the railway tracks (red area), and remains stationary in all three subsequent images. It does not enter the red area but is positioned dangerously close to it. |
| q023 | 10th_DSCF0375 | 123–136 | false | moving_normal, moving_normal, moving_slow_or_brief_stop | B | In images 2-4, vehicles are seen crossing or stopping very close to the tracks, with some partially within the orange areas adjacent to the red tracks. A dark sedan is in the orange area in image 2, a white van enters an |
| q024 | 10th_DSCF0375 | 381–391 | false | moving_slow_or_brief_stop | B | In images 2-4, vehicles are seen crossing or stopping very close to the tracks, with parts of them entering the orange areas or touching the red track boundaries. The vehicles move across the crossing between the images, |
| q025 | 10th_DSCF0375 | 418–422 | false | moving_normal | B | In images 2-4, a dark-colored sedan is stopped on the road immediately adjacent to the railway tracks, positioned within the orange outlined area. The vehicle remains stationary across all three images, not moving or ent |
| q026 | 10th_DSCF0375 | 436–441 | false | moving_normal | C | In images 2-4, several vehicles are visible driving through or near the crossing, with some parked on the right side adjacent to the tracks. The red area (tracks) remains empty of any vehicle, and the orange areas (buffe |
| q027 | 10th_DSCF0375 | 465–469 | false | moving_normal | C | A black pickup truck is seen crossing the tracks in image 2, moving from left to right and partially overlapping the red area. In image 3, it has moved further right and is now mostly within the orange area, still very c |
| q028 | 10th_DSCF0375 | 478–482 | false | moving_normal | C | In images 2-4, a white SUV is seen crossing the tracks, entering the orange area adjacent to the red tracks in image 2, then moving out of the orange area and onto the road in image 3, and finally exiting the frame in im |
| q029 | 10th_DSCF0375 | 484–489 | false | near_behind_stop_line | B | In images 2-4, a black car is parked on the right side of the road, very close to the tracks, within the orange area. A dark pickup truck enters the frame from the left and crosses the tracks, moving through the red area |
| q030 | 10th_DSCF0375 | 493–500 | false | near_behind_stop_line, moving_normal | C | In images 2-4, vehicles are seen crossing the tracks, with one black car entering the orange area next to the tracks in image 2, and another silver car following in image 3. The vehicles move through the crossing and are |
| q031 | 10th_DSCF0390 | 6–11 | false | moving_normal | B | A dark grey pickup truck enters the scene and moves across the crossing, stopping with its front wheels in the orange area adjacent to the red tracks. The truck remains stationary in this position across images 2-4, not  |
| q032 | 10th_DSCF0390 | 225–231 | real | near_foul_zone | A | A black sedan enters the crossing and stops with its rear wheels on the railway tracks (inside the red area) in image 3, and remains there through image 4. A white car is parked on the right side of the road, partially w |
| q033 | bicentennial_DSCF0009 | 472–476 | real | near_exit_side | C | In images 2-4, vehicles are seen driving across the crossing, with some passing through or very close to the orange areas adjacent to the red tracks. No vehicle is stopped inside the red area or stuck in the orange area. |
| q034 | bicentennial_DSCF0015 | 120–124 | false | moving_normal | C | In images 2-4, vehicles are present in or very near the orange and red outlined areas. A black pickup truck is in image 2, partially within the orange zone. In image 4, a red SUV is also positioned within the orange zone |
| q035 | bicentennial_DSCF0015 | 181–185 | false | moving_normal | C | In images 2-4, vehicles are seen driving through or past the crossing, with none stopping on or directly next to the tracks. The red and orange outlined areas remain empty of any stationary or obstructing objects. The ve |
| q036 | bicentennial_DSCF0015 | 206–216 | false | moving_normal | C | In images 2-4, a dark grey SUV is seen driving across the crossing, moving from left to right. It enters the orange area (adjacent to the red tracks) as it crosses, but does not stop or remain inside the red area. The ve |
| q037 | bicentennial_DSCF0015 | 218–222 | false | moving_normal | C | In images 2-4, a grey sedan crosses the tracks (within the red area) and moves out of frame. A red taxi enters the frame and crosses the tracks, also moving through the red area. Both vehicles are moving and do not remai |
| q038 | bicentennial_DSCF0015 | 249–254 | false | moving_normal | C | In images 2-4, vehicles are seen driving through or very close to the orange areas adjacent to the red tracks, but none are stopped inside the red area or touching the tracks. The vehicles move across the crossing betwee |
| q039 | bicentennial_DSCF0015 | 359–364 | false | moving_normal | C | In images 2-4, vehicles are seen moving through or near the crossing, with some entering the orange areas adjacent to the red tracks, but none are stopped inside the red area or touching the tracks. The vehicles are in m |
| q040 | bicentennial_DSCF0022 | 193–199 | false | moving_normal | C | In images 2-4, vehicles are seen driving across or near the crossing, with some passing through the orange areas adjacent to the red tracks. No vehicle is stopped inside the red area or stuck in the orange area. The vehi |
| q041 | bicentennial_DSCF0022 | 201–206 | false | moving_normal, moving_normal | B | In images 2-4, a silver SUV is seen entering and stopping within the orange area adjacent to the red tracks, and it remains there across the frames. The orange area highlights the danger zone next to the tracks, while th |
| q042 | bicentennial_DSCF0022 | 337–343 | false | moving_slow_or_brief_stop | C | In images 2-4, vehicles are seen driving through or very close to the orange areas adjacent to the red tracks, but none are stopped inside the red area or touching the tracks. The vehicles move through the crossing, with |
| q043 | bicentennial_DSCF0022 | 454–458 | false | moving_normal | C | In images 2-4, vehicles are present in or very near the red and orange outlined areas around the tracks. A dark SUV enters the orange zone in image 2, a silver SUV crosses into the orange zone in image 3, and a white pic |
| q044 | bicentennial_DSCF0053 | -0–5 | false | moving_normal | C | In images 2-4, vehicles are seen driving across or near the crossing, with some positioned within the orange areas adjacent to the red tracks, but none are stopped inside the red area. The vehicles move through the scene |
| q045 | bicentennial_DSCF0053 | 354–359 | false | moving_normal | C | In images 2-4, vehicles are seen driving across or very close to the railway tracks, with some vehicles entering or passing through the orange areas adjacent to the red tracks. The vehicles are in motion and do not remai |
| q046 | bicentennial_DSCF0053 | 430–434 | false | moving_normal | C | In images 2-4, vehicles are seen driving across the crossing, with some passing very close to the tracks (within the orange area) but none are stopped inside the red area or touching the tracks. The vehicles move through |
| q047 | bicentennial_DSCF0053 | 454–459 | false | moving_normal | C | In images 2-4, vehicles are present in or very near the orange and red outlined areas. A white pickup truck is in the orange area in image 2, then moves into the red area in image 3 before exiting. A white SUV enters the |
| q048 | bicentennial_DSCF0064 | 486–490 | false | moving_normal | C | In images 2-4, vehicles are seen moving through or past the crossing, with one white pickup truck entering from the left and another vehicle moving right. None of the vehicles are stopped on or next to the tracks within  |
| q049 | bicentennial_DSCF0064 | 500–506 | false | moving_normal | B | In images 2-4, a vehicle enters the orange area adjacent to the red tracks, moving across the crossing from left to right. It is not stopped on the tracks (red area) but is clearly in the danger zone next to them. The ve |
| q050 | bicentennial_DSCF0064 | 509–517 | false | moving_normal | C | In images 2-4, a vehicle is seen driving across the crossing, passing through the red and orange outlined areas. It moves from left to right between the images, exiting the frame by image 4. The vehicle is not stopped or |
| q051 | bicentennial_DSCF0066 | 339–352 | real | near_foul_zone, near_foul_zone | C | In images 2-4, a vehicle is seen driving through the crossing area, passing over or very near the red-outlined tracks, but it does not stop or remain inside the red or orange zones. The vehicle moves from left to right a |
| q052 | bicentennial_DSCF0066 | 372–380 | real | on_track_slow_long | C | A dark-colored vehicle enters the frame and moves across the crossing, passing through the red area (railway tracks) and the orange areas (zones adjacent to the tracks) between images 2 and 4. The vehicle is in motion an |
| q053 | bicentennial_DSCF0066 | 441–448 | real | near_foul_zone | C | In images 2-4, a vehicle (appearing as a dark SUV or truck) is visible crossing the tracks, moving from left to right. It enters the orange area adjacent to the tracks in image 2, moves across the red tracks in image 3,  |
| q054 | bicentennial_DSCF0066 | 475–518 | real | near_foul_zone, near_foul_zone, moving_normal | C | In images 2-4, a vehicle is visible driving across the crossing, moving from right to left, and passes through the red and orange outlined areas. It is not stopped or lingering; it moves through the scene. |
| q055 | bicentennial_DSCF0350 | 45–51 | false | moving_normal | C | In images 2-4, vehicles (a white car, an orange bus, and a black car) are seen driving across or near the crossing, with none stopped inside the red track area or touching the orange buffer zone. The vehicles move throug |
| q056 | bicentennial_DSCF0350 | 535–542 | false | moving_normal | B | In images 2-4, a silver car enters from the left and stops in the orange area adjacent to the red tracks, while a white SUV crosses the intersection from right to left. The silver car remains stationary in the orange are |
| q057 | bicentennial_DSCF0384 | 29–39 | false | moving_normal, moving_normal | C | In images 2-4, vehicles are seen moving across the crossing, with a white car (image 4) and several trucks (images 2-4) passing through or near the tracks. None of the vehicles are stopped inside the red area or touching |
| q058 | bicentennial_DSCF0385 | 403–418 | real | near_foul_zone, near_foul_zone | C | In images 2-4, vehicles are seen driving through or waiting in the intersection near the tracks, but none are stopped inside the red area (tracks) or within the orange areas (danger zones next to tracks). The vehicles mo |
| q059 | bicentennial_DSCF0385 | 420–434 | unlabelled |  | C | In images 2-4, vehicles are seen driving through or past the crossing, with none stopping inside the red area (tracks) or in the orange areas (danger zones adjacent to tracks). The vehicles move across the frame, and no  |


## What it shows

- **As a filter it breaks the recall rule.** Dropping what the VLM calls passing / waiting back / nothing loses 4 (8B) or
  5 (4B) of the 14 events the queue adds beyond YOLO. It drops only 36% (8B) / 47% (4B) of the false items.
- **Why** (frames checked by eye):
  - Boundary calls: a car waiting at the edge of an orange area is "stopped right next to the tracks" (5 of 6 debris
    controls, many false items at 10th_DSCF0311). The description is right; the zone judgement is not.
  - Cars cut off by the bottom of the frame at night (bicentennial_DSCF0066) look like passing traffic.
  - Three frames spread over a long item also show other cars passing, so "passing" wins.
  - It sometimes says "on the tracks" for a car that is beside them.
- **Debris:** it keeps 88% (8B) / 96% (4B) of the pasted objects and names them as an object about half the time, but it
  also keeps 5 of 6 controls, so it is not specific.
- **Use:** a written description for the operator next to each CHECK item, not an automatic filter (as in E9–E12).
- **To try:** a full-resolution crop of the zone; frames 1 s apart from the stretch where the V-JEPA score is highest;
  the V-JEPA hot patches drawn as a box to ask about (S6 style); a larger model.

## Collage views (E33b, 2026-10-23)

Same 90 items, Qwen3-VL-8B in full precision on a Colab L4 (Hugging Face, ~6 s per item): 4 separate images; one 2x2
collage of the same 4 pictures; one 3x3 collage with 8 frames. Tiles labelled EMPTY / t = ... s.

- **Collages make the model call almost everything 'passing' (C):** 41 of 90 items with separate images, 59 with the 2x2
  collage, 70 with the 3x3. It reads the grid as a movement sequence and describes motion even for a car standing still
  for 17.5 s (q000).
- Real items kept: 6 / 4 / 1 of 12; events left: 6 / 4 / 1 of 14; debris kept: 21 / 13 / 9 of 24. False items dropped
  rise (29 / 40 / 41 of 45), but recall collapses. **Separate images are better** for this model and task.
- Full precision on Colab vs 4-bit on the Mac (separate images): 2.5x faster, keeps fewer real items (6 vs 8 of 12)
  and drops more false ones (29 vs 16 of 45).
