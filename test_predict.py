from PIL import Image
import os
import numpy as np

try:
    from app import predict
except Exception as e:
    print('Failed to import predict from app.py:', e)
    raise


def get_demo_image(path='demo/demo.png'):
    if os.path.exists(path):
        return Image.open(path).convert('RGB')
    # create a random RGB image 64x64
    arr = (np.random.rand(64,64,3) * 255).astype('uint8')
    return Image.fromarray(arr)


def main():
    img = get_demo_image()
    models = ['Baseline CNN', 'Prototypical Network', 'Matching Network']
    shots = [1,5,10]
    for m in models:
        for s in shots:
            try:
                cls, conf, probs = predict(img, m, s)
                print(f'Model={m}, {s}-shot -> Predicted: {cls}, Confidence={conf:.3f}')
            except Exception as e:
                print(f'Error running predict for {m} {s}-shot:', e)

if __name__ == '__main__':
    main()
