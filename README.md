# Pet Image Classifier

Project code for the "Classifying Pet Images" project in RMIT's AI Programming with Python Nanodegree (conducted by Udacity). It classifies images with three pretrained CNN architectures and compares how well each one tells dogs from non-dogs and identifies dog breeds.

The true label of each image comes from its filename (`Golden_retriever_05182.jpg` is a golden retriever), so no separate label file is needed.

## Contents

| File | Purpose |
|------|---------|
| `check_images.py` | Entry point: runs the whole pipeline and prints the results |
| `get_input_args.py` | Command-line arguments |
| `get_pet_labels.py` | Builds the true labels from the image filenames |
| `classify_images.py` | Classifies each image and compares it with its label |
| `adjust_results4_isadog.py` | Marks each label and classification as dog / not dog, using `dognames.txt` |
| `calculates_results_stats.py` | Computes the summary percentages |
| `print_results.py` | Prints the summary and, optionally, the misclassifications |
| `classifier.py` | Loads the pretrained model and classifies one image |
| `test_classifier.py` | Small script that exercises `classifier.py` on its own |
| `print_functions_for_lab_checks.py` | Course-provided checks for each step |
| `dognames.txt` | Dog breed names used to decide whether a label is a dog |
| `imagenet1000_clsid_to_human.txt` | ImageNet class id to name mapping |
| `pet_images/` | 40 sample images (dogs and other animals) |
| `uploaded_images/` | 4 extra test images |
| `*_pet-images.txt`, `*_uploaded-images.txt` | Saved output of each model on each image folder |

## Running

```bash
pip3 install -r requirements.txt

python check_images.py --dir pet_images/ --arch vgg --dogfile dognames.txt
```

| Option | Default | Description |
|--------|---------|-------------|
| `--dir` | `pet_images/` | Folder of images to classify |
| `--arch` | `vgg` | Model: `resnet` (ResNet-18), `alexnet` (AlexNet) or `vgg` (VGG-16) |
| `--dogfile` | `dognames.txt` | File of dog breed names |

To run all three models and save each output to a text file:

```bash
sh run_models_batch.sh            # on pet_images/
sh run_models_batch_uploaded.sh   # on uploaded_images/
```

The pretrained weights are downloaded by torchvision on first use.

## Dependencies

`torch`, `torchvision` and `Pillow`, listed in `requirements.txt`. `classifier.py` loads weights with the `weights=` API, which needs torchvision 0.13 or later.
