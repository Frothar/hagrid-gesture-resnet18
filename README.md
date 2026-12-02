# ResNet-18: hand gesture recognition (HaGRID)

ResNet-18 pretrained on ImageNet and fine-tuned to classify **19 classes**
(18 static hand gestures + `no_gesture`) on hand crops from the
[HaGRID](https://github.com/hukenovs/hagrid) dataset.

The weights are published as a [GitHub Release](https://github.com/Frothar/hagrid-gesture-resnet18/releases/latest).

## Test results

Test set: 18,982 images of 1,086 people who do not appear in the training set
(official HaGRID split by `user_id`).

| metric | value |
|---|---|
| accuracy | 0.9952 |
| top-3 accuracy | 0.9996 |
| macro F1 | 0.9952 |
| latency (batch 1, Apple M2 Pro, MPS) | 2.3 ms |

## Classes (index order)

`call`, `dislike`, `fist`, `four`, `like`, `mute`, `no_gesture`, `ok`, `one`, `palm`, `peace`, `peace_inverted`, `rock`, `stop`, `stop_inverted`, `three`, `three2`, `two_up`, `two_up_inverted`

## Input and checkpoint format

- Input: RGB image resized to 256 px (shorter side), center crop 224×224,
  normalized with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
- `resnet18.pt` is a PyTorch dict with the keys `model_name`, `classes`, `img_size` and
  `state_dict` (a torchvision `resnet18` whose `fc` layer has 512 → 19 outputs).

```python
import torch
from torchvision.models import resnet18

ckpt = torch.load("resnet18.pt", map_location="cpu", weights_only=True)
model = resnet18(num_classes=len(ckpt["classes"]))
model.load_state_dict(ckpt["state_dict"])
model.eval()
```

SHA-256 of `resnet18.pt`: `ad27e30c3eb0ed61f4d2f54ec707928987a8860317b0ffe523da81cc70ac77c6`

## License

Trained on HaGRID (Kapitanov et al., WACV 2024), licensed CC BY-SA 4.0; these weights are
shared under the same license.
