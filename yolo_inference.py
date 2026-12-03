from ultralytics import YOLO

model = YOLO('models/best.pt',)
results = model.predict('video/video_sample.mp4',save=True,)
print(results[0])

print('=========================')
for box in results[0].boxes:
    print(box)

