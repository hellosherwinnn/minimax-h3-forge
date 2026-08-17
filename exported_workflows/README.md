# H3 latest ref2va API workflows

These JSON files are ComfyUI API prompt graphs generated from ajie_h3_5s_ref_test.py.
They are the same shape that the script posts to /prompt, not the full visual canvas workflow format.

Files:
- h3_latest_ref2va_encode_api_workflow.json: local encode graph; generates conditioning.pt using MiniMaxH3ReferenceToVideo.
- h3_latest_ref2va_decode_api_workflow.json: local decode graph; turns the remote output latent.pt into MP4.

Before running the encode JSON manually, put these images into ComfyUI/input or change the LoadImage names:
- evil_bunny_lost_15s_last_frame.png = previous scene ending frame / Picture 1
- evil_bunny_front.png = bunny reference / Picture 2
- evil_bunny_right_side.png = bunny reference / Picture 3
- evil_bunny_back.png = bunny reference / Picture 4

Also replace TASK_ID in the conditioning/latent paths with the real task folder if you run outside the Python script.
