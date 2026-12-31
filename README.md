# Gallus E-1

Open-source AI to help farmers catch poultry disease early, using a phone photo of droppings.

The app flags possible signs of disease, suggests what to do next, and says when to call a vet. **It does not diagnose, and it does not replace a vet.**

**The name:** *Gallus* is the genus chickens belong to. E stands for early detection. 1 is the first version.

## Why

I'm from Namakkal, Tamil Nadu, India's egg capital, and I come from an agri business background. When disease hits a flock, the hens suffer first and the farmer loses next. Often nobody knows what it is until it has started to spread. This project aims to help farmers call a vet sooner.

## Status

Early. Please read this before using it.

| Part | State |
|---|---|
| API and web page | Working, needs a trained model |
| Training pipeline | Ready, runs on GitHub Actions |
| Trained model | See [Releases](../../releases). If it is empty, there isn't one yet. |
| Advice text | Draft. **Not reviewed by a vet.** |
| Tested on Indian farms | Not yet |

It looks for signs of Coccidiosis, Salmonella and Newcastle disease. **It does not detect bird flu.** If birds die suddenly, call your vet or the Animal Husbandry Department straight away.

## Run it

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest
uvicorn api.main:app --reload
```

Open http://localhost:8000. Until you train a model, the page will tell you there isn't one.

## Run with Docker

You need Docker. Build the image once, then start the API and the web page with
one command. The model stays outside the image: mount your `models` folder into
the container so the image can be shared and the model swapped without a rebuild.

```bash
docker build -t gallus-e1 .
docker run --rm -p 8000:8000 -v "$PWD/models:/app/models" gallus-e1
```

Open http://localhost:8000. Put `model.onnx` in `models/` before starting (see
[Get the trained model](#get-the-trained-model)); if the folder is empty or
missing, the page will tell you there is no model. On Windows, use
`-v "%cd%\models:/app/models"` in Command Prompt or
`-v "${PWD}\models:/app/models"` in PowerShell.

## Get the trained model

Download `model.onnx` from the latest [release](../../releases) into a folder named `models`, then restart the API.

## The training pipeline

Open the **Actions** tab, choose **Train model**, then **Run workflow**. No local setup or GPU is needed. It will:

1. Download the lab-tested photos and check that the files are intact
2. Train a small model (MobileNetV3), chosen to suit low-end phones
3. Test it on photos it has not seen, then run it inside the API
4. **Quality gate:** stop if it catches less than 70% of any one class
5. Publish the model as a release, with a report

The gate looks at each disease, not only overall accuracy, because a missed disease is the costly mistake. The 70% is a starting point, not a medical standard.

To run the same steps on your own computer:

```bash
pip install -r ml/requirements.txt
python ml/get_data.py --out data
python ml/train.py --data data
python ml/check_model.py models/metrics.json
```

## Known limits

- The dataset comes from two regions of Tanzania. Results on Indian farms may be worse.
- It is small: 1,255 photos, only 186 of them Newcastle. Test scores for Newcastle rest on about 27 photos, so they can swing a lot.
- Similar photos from one farm can land in both the training and test sets, which makes scores look better than they are.
- Many other diseases also change droppings. The model only knows the ones above.

## Help build it

See [CONTRIBUTING.md](CONTRIBUTING.md). Vets and farmers are as welcome as developers, and no code is needed to help.

## Dataset credit

Machuve, D., Nwankwo, E., Lyimo, E., Maguo, E., and Munisi, C. (2021). *Machine Learning Dataset for Poultry Diseases Diagnostics - PCR annotated* (Version 3). Zenodo. https://doi.org/10.5281/zenodo.5801834. Licensed under CC BY 4.0. We resize the photos for training. They are not included in this repo.

The same team has a larger set of 6,812 farm-labelled photos: https://doi.org/10.5281/zenodo.4628934

## License

Code: [MIT](LICENSE).
