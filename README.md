![Airbnb Prices in Istanbul](assets/poster.png)

# Airbnb Prices in Istanbul

What sets the price of one night in an Istanbul Airbnb, and how well can a model predict it from the listing page?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedDatori/AirbnbPricing-Predictor/blob/main/main.ipynb)

Machine learning project by **Ahmed Can**. I started it in January 2025 as a small Keras model on the
"Airbnb Prices in European Cities" dataset, and rebuilt it in December 2026 with new
data and a proper study.

## Contents

1. [The idea](#the-idea)
2. [Results](#results)
3. [The models](#the-models)
4. [How it works](#how-it-works)
5. [The notebook](#the-notebook)
6. [How to run it](#how-to-run-it)
7. [Files](#files)
8. [Data](#data)
9. [Limitations](#limitations)
10. [Author](#author)

## The idea

A host in Istanbul puts a flat on Airbnb. What should one night cost? And what actually sets the price: the size,
the location, the amenities, the reviews, the host, or the words in the description?

I use one snapshot of every Istanbul listing from [Inside Airbnb](https://insideairbnb.com/get-the-data/)
(25 September 2026) and answer this in three steps:

| Step | What I do |
|---|---|
| Predict | median baselines → linear regression → gradient-boosted trees (LightGBM) → a neural network |
| Explain | SHAP values, and training the model again without one group of features at a time |
| Check | where and why the model is wrong |

**Prices are in Turkish lira, and the lira loses value fast** (1 EUR was about 36 TRY in January 2025 and about
56 TRY in September 2026). I handle this in a simple way:

- **One snapshot only.** All prices were collected on the same two days, so inflation does not change them
  inside the data.
- **The models predict the log of the price.** They learn relative differences ("a pool adds 13%"), which do
  not change much with inflation.
- **Errors are also reported in %**, which still make sense after the lira moves. The TRY numbers are also given
  in euro at the rate of the snapshot date.

**The split is by host.** 40% of the listings belong to hosts with 10 or more listings, often with near-identical
flats and prices. With a random split, the model would "recognise" a host's flats in the test set. So all
listings of one host are in the same part, and the test set only has hosts the models have never seen.

## Results

Test set: **1,722 listings from hosts the models never saw.** All choices were made on the validation set; the
test set was used once, at the end.

| Model | MAE (TRY) | Median % error | Within 25% | R² (log price) |
|---|---|---|---|---|
| Global median | 2,347 | 36.9 | 34.0% | 0.00 |
| Median per district | 2,266 | 35.0 | 36.4% | 0.06 |
| Median per district + room type | 2,152 | 30.7 | 41.3% | 0.14 |
| Linear regression | 1,624 | 22.1 | 55.3% | 0.57 |
| Text only (TF-IDF + ridge) | 1,820 | 26.8 | 47.4% | 0.41 |
| Neural network (128 → 64) | 1,435 | 20.6 | 58.2% | 0.64 |
| **LightGBM (final)** | **1,358** | **19.1** | **60.4%** | **0.68** |
| LightGBM + text | 1,339 | 18.8 | 62.8% | 0.69 |

- **MAE** is how many lira the prediction is off per night, on average. **Median % error**: half of the listings
  are predicted closer than this. **Within 25%**: share of listings predicted less than 25% off.
- The final model is off by **about 1,360 TRY a night on average (about €24)**. For a typical listing it is
  **about 19% off**. That is about half the error of guessing the district's median price.
- **The neural network beats the linear model but not LightGBM.** This is the usual result for tables of mixed
  features (Grinsztajn et al., NeurIPS 2022): tree models are hard to beat there.
- Adding the listing text gave only 0.3 points on validation, less than the difference between two random seeds
  (0.4). So I kept the simpler model without text. On test the text is again 0.3 points better: it helps a
  little, at most.

![Median % error on test](figures/test_results.png)

### What drives the price

I train the final model again **without one group of features** and see how much worse it gets on validation
(median % error 18.8% with all features):

| Removed group | Error goes up by |
|---|---|
| Size and type (room type, guests, bedrooms, bathrooms, …) | **+6.8 points** |
| Amenities (pool, dishwasher, water view, … 16 features) | +3.4 |
| Location (district, coordinates, distance to Taksim / Sultanahmet) | +1.4 |
| Host (superhost, number of listings, years on Airbnb) | +0.7 |
| Booking rules (minimum nights, availability) | +0.1 |
| Reviews (number, rating, scores) | −0.1 |

- **Size comes first by far.** A whole home for 8 costs about three times a home for 2.
- **Amenities are second**, partly because they also describe the size: a dishwasher and a washer say "a real
  family flat", not "a room".
- **Location matters less than one might think.** Once the size is known, the model changes the price by between
  about −13% and +16% for 80% of the listings because of the location. It changes from street to street, not
  only by district: inside Beyoğlu, Galata gets +13% and Tarlabaşı −10%.
- **Reviews add nothing new.** The model uses the review scores (SHAP), but when they are removed, other features
  carry the same information.
- **A sea view** goes with a 50% higher median price in the raw data, but the model gives only about +6% to the
  view itself. The rest comes from what goes with a sea view: bigger, better-placed homes with more amenities.

![What the model adds for the location](figures/location_effect.png)

### Where the model is wrong

The model pulls every price **towards the middle**:

| Price group (test) | Price (TRY) | MAE (TRY) | Median % error | Median bias |
|---|---|---|---|---|
| Cheapest 20% | under 2.7k | 764 | 30.1 | **+30%** (too high) |
| 2nd | 2.7k–3.7k | 647 | 14.9 | +6% |
| 3rd | 3.7k–5.0k | 855 | 15.9 | +3% |
| 4th | 5.0k–6.7k | 1,205 | 16.4 | −2% |
| Most expensive 20% | over 6.7k | 3,311 | 23.6 | **−18%** (too low) |

Two listings can look the same in the data and still have very different prices, because of things the data
does not show: the photos, the finish, the exact view. When the model cannot tell them apart, it guesses the
middle. Many of the very worst errors are listings whose price does not match their own description, for
example a hostel listed as an "entire home for 16" with the price of one bed.

Also harder: private rooms (23% vs 18% for whole homes), new listings with 1–5 reviews (22% vs 16% for 100+
reviews), and small hosts (about 21% vs 18% for hosts with 10+ listings).

![Bias by price group](figures/bias_by_price.png)

### Why the split by host matters

The same LightGBM model, trained on a random split instead:

| Split | Median % error on test |
|---|---|
| Random split, all test listings | 14.5 |
| Random split, host also in train (87% of test) | 13.4 |
| Random split, new host (13% of test) | 24.8 |
| **Split by host (my setup)** | **19.1** |

A random split would have promised about 14.5%. For a listing from someone new, the honest number is about 19%.
The text-only model is fooled even more (20.6% with a random split, 26.8% by host), because hosts copy the same
description to all their flats.

## The models

All models predict the log price from the same 41 features.

| Model | How it is built | Size |
|---|---|---|
| Median baselines | the median price of the district (and room type) in the training set | a lookup table |
| Linear regression (ridge) | one weighted sum of the 84 prepared inputs | 85 weights |
| **LightGBM** | 266 small decision trees, each one correcting the errors of the trees before it | 266 trees, 63 leaves each, about 16,500 yes/no splits |
| Neural network | 84 inputs → Dense 128 (ReLU) → Dropout 0.2 → Dense 64 (ReLU) → Dropout 0.2 → Dense 1 | 19,201 weights |

**LightGBM has no layers.** It starts from the average log price. Tree 1 asks up to 62 yes/no questions
("bedrooms > 1?", "less than 2 km from Taksim?", "has a pool?") and sorts each listing into one of 63 leaves;
each leaf adds a small correction. Tree 2 corrects what is still wrong, and so on. Training stops when the
validation error stops improving.

**The neural network** gets the same features as the linear model (numbers scaled, categories one-hot encoded,
84 inputs). Each Dense layer computes weighted sums of all its inputs and applies ReLU; Dropout switches off 20%
of the units at random during training so the network cannot memorise the training set. I tried 32 → 16,
128 → 64 and 256 → 128 → 64 units; the middle one was best on validation. Early stopping keeps the weights from
the best validation epoch.

![Training the network](figures/network_training.png)

**Other work.** The closest study is Akalın and Alptekin (FedCSIS 2024, Galatasaray University), also on Inside
Airbnb Istanbul data (March 2024, random 80/20 split, raw TRY prices up to 8,000): XGBoost reached an adjusted
R² of 0.40, and 0.49 after adding city data such as transport stops. On New York data, Rezazadeh Kalehbasti et
al. (2021) reached R² 0.69 on log price with an SVR, and 0.67 with a small 20 → 5 → 1 neural network, also with
a random split. My LightGBM reaches R² 0.68 on log price (0.61 on raw TRY) with the harder split by host. The
setups differ, so these numbers are only roughly comparable.

## How it works

1. **Download** the Istanbul `listings.csv.gz` from Inside Airbnb (27,232 listings, 90 columns).
2. **Clean.** Keep listings that have a price, a minimum stay of 30 nights or less, at least one review in the
   last 12 months, and a price between 750 and 40,000 TRY. 11,660 listings are left. The minimum-stay rule
   removes the most: a third of all Istanbul listings ask for exactly 100 nights, probably because of Turkey's
   2024 law on tourist rentals, which covers stays shorter than 100 days.
3. **Features** (41): room and property type, guests, bedrooms, beds, bathrooms; district, coordinates and
   distance to Taksim and Sultanahmet; 15 yes/no amenities and the number of amenities; review counts and
   scores; host details; minimum nights and availability. Columns that leak the price (like estimated revenue)
   are not used.
4. **Split by host:** 8,236 train, 1,702 validation, 1,722 test listings. No host is in two parts.
5. **Models:** median baselines, ridge regression, LightGBM (small search over tree size, early stopping), a
   neural network (three sizes, early stopping), and a text model (TF-IDF of the title and description → ridge).
6. **Explain** with SHAP values (LightGBM computes them itself) and by removing one feature group at a time.
   Three extra seeds show how much the result moves by chance (0.4 points).
7. **Test once**, then error analysis by price, room type, reviews, district and host size, a check of the
   random vs host split, and a look at the worst predictions.

## The notebook

Everything is in [`main.ipynb`](main.ipynb), with the outputs of my run saved in it.

| Section | What it does |
|---|---|
| 1. Setup | Imports, Google Drive, folders, plot style |
| 2. Download the data | Get the Inside Airbnb snapshot (14 MB) |
| 3. First look | The columns, the price format, inflation |
| 4. Clean the data | Five filters, with the count after each |
| 5. Explore | Price distribution, map, districts, size |
| 6. Features | Bathrooms, distances, amenities, host |
| 7. Train / validation / test split | Split by host, and why |
| 8. How I measure the error | MAE, median % error, within 25%, R² |
| 9. Baselines | Three median rules |
| 10. Linear regression | Ridge, penalty chosen on validation |
| 11. LightGBM | Small search, early stopping, seed noise |
| 12. A neural network | Layers explained, three sizes, training curve |
| 13. What drives the price? | Text, remove-one-group, SHAP, location map |
| 14. Test set (used once) | All models on test |
| 15. Error analysis | By price, room type, reviews, district, host; random vs host split; worst cases |
| 16. Save the results | CSVs in `results/` |
| 17. Summary | What I found, and the limits |

The whole notebook runs in about 5 minutes on a free Colab CPU runtime. No GPU is needed.

## How to run it

1. Click **Open in Colab** at the top of this page.
2. **Runtime → Run all.** A normal free CPU runtime is enough.
3. Allow access to Google Drive when Colab asks. Everything the notebook makes (data, figures, results) is saved
   in `My Drive/Projects/Airbnb Pricing Predictor/`. Change `ROOT` in section 1 for another folder.

Colab already has every package the notebook needs. The saved run was made on a Colab CPU runtime, started
from the terminal with the Colab CLI (`google-colab-cli`: `colab new`, then `colab exec -f main.ipynb`). Drive cannot be mounted from the CLI, so that run saved on the Colab machine, and I
copied the folder to Drive afterwards.

To run it on your own computer instead, `pip install -r requirements.txt jupyter`; it then saves next to the
notebook.

If Inside Airbnb removes this snapshot one day, pick the newest Istanbul snapshot on their
[download page](https://insideairbnb.com/get-the-data/) and change `SNAPSHOT` in section 1. The numbers will then
be a bit different.

## Files

```
main.ipynb              the whole project, with outputs
requirements.txt        package versions of the Colab run
assets/poster.png       poster
figures/                plots made by the notebook
results/                metrics as CSV:
  test_results.csv          every model on the test set
  validation_results.csv    every model on the validation set
  lightgbm_search.csv       the LightGBM settings I tried
  network_search.csv        the three network sizes I tried
  feature_groups.csv        remove one feature group at a time
  shap_importance.csv       mean |SHAP| of every feature
  errors_by_price_group.csv errors and bias for 5 price groups
  cleaning_steps.csv        listings left after each cleaning step
LICENSE                 MIT (for the code)
```

The data itself is not in the repo (see below). It is in the `data` folder in Drive.

## Data

Inside Airbnb. (2026). *Istanbul Airbnb listings data, September 2026* (snapshot of 25 September 2026)
[Data set]. https://insideairbnb.com/get-the-data/

The data is published under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
licence. Inside Airbnb asks users to download the data once and not to republish it, so the notebook downloads
it, and this repo only contains results computed from it. The MIT licence of this repo covers the code, not the
data.

**Related work**

- Ö. Akalın and G. Isiklar Alptekin. *Enhancing Airbnb Price Predictions with Location-Based Data: A Case Study
  of Istanbul.* FedCSIS 2024. https://annals-csis.org/Volume_39/drp/7603.html
- P. Rezazadeh Kalehbasti, L. Nikolenko and H. Rezaei. *Airbnb Price Prediction Using Machine Learning and
  Sentiment Analysis.* CD-MAKE 2021. https://arxiv.org/abs/1907.12665
- L. Grinsztajn, E. Oyallon and G. Varoquaux. *Why do tree-based models still outperform deep learning on
  typical tabular data?* NeurIPS 2022.

## Limitations

- One city and one snapshot, with one price per listing, for one specific night. A price on a Tuesday in October
  is not a price on New Year's Eve.
- The prices are what hosts ask, not what guests actually paid.
- The price filter (750–40,000 TRY) also removes extreme prices from the test set, so the models were only tested
  on "normal" listings.
- One split (by host, one seed), and settings chosen on one validation set, not with cross-validation.
- The models only see the listing's columns and text, not the photos.
- SHAP values and the remove-a-group test describe the model, not cause and effect. "+6% for a sea view" is what
  the model gives, not what a host would earn.

## Author

**Ahmed Can**, AI Engineering, Bahçeşehir University, Istanbul.
