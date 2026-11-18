# Habitable-world-ML

## Problem Statement 
Current space exploration has offered humanity a variety of discoveries since the *landing on the moon*. All this data has been compiled and it is currently analyzed by space agencies. Nevertheless, there are some areas where the complexity skyrockets. The complex task that this project handles is the **potential habitability of known exoplanets**, where analysis can be tricky because it depends on multiple planetary properties, such as planetary sizes. In addition of the analysis of a exoplanet's features, there is not a **specific/standard** convention for the definition of `what can be described as a habitable exoplanet?`. Therefore, the developers needs to make a product that takes into considerations these conditions.  

## Scope 
*The project aims to apply machine learning techniques to identify habitable candidates from exoplanets to support the cost of further follow-up on these candidates*</br>

The project proposes a machine learning approach to analyze exoplanet data, and identify patterns associated with it that can potentially be associated with habitable environments. </br>

To discover these possible candidates, the proposed ML model will be trained on live, current data from *TESS*, and will identify and classify the candidates into **habitable** or **non-habitable** exoplanets.</br>

## Datasets
The ML project will be using the data provided in parthership with NASA's TESS mission. For the first iteration, it will be using: 
- **The Transiting Exoplanet Survey Satellite (TESS)**: It can be described as an all-sky transit survey. It's purpose is to detect Earth-size planets orbiting bright stars. The planets are detected for follow-up observations such as plannet mass or atmospheric compositions [1]
- **The Habitable Worlds Catalog (HWC)**: The dataset contains a list of 70 potentially habitable worlds from the known exoplanets. The dataset is divided into two categories: Rocky planets that might contain surface liquid water (*Conservatieve sample*), and water worlds that has a lower habitable percentage, but are still included (*Optimistic sample*) [2]

## Links that are interesting to check 
This section is to add links that might be useful to the current project. 
- NASA Exominer Project: Project that shows a machine learning workspace to analyze astronomical observations from exoplanet survey missions to identify transiting planet candidates.[3] </br>

## References 
[1] Mikulski Archive for Space Telescopes (MAST), “TESS,” Space Telescope Science Institute. [Online]. Available: [TESS Mission Data Archive](https://archive.stsci.edu/missions-and-data/tess?utm_source=chatgpt.com). [Accessed: Oct. 26, 2026].</br>
[2] Planetary Habitability Laboratory, University of Puerto Rico at Arecibo, “The Habitable Worlds Catalog (HWC).” [Online]. Available: https://phl.upr.edu/hwc. [Accessed: Oct. 26, 2026].</br>
[3] NASA Ames Research Center, “ExoMiner: Automating the vetting and validation of planet candidates from photometry survey missions,” GitHub repository. [Online]. Available: https://github.com/nasa/ExoMiner. [Accessed: Oct. 26, 2026].</br>


## Running the pipeline
The code runs inside the image from the `docker` repo (build it once with `docker build . -t ml-env`).
From the root of this repo:

```
docker run -it --rm -v .:/work -w /work ml-env python3 src/baseline.py
```

Options: `--refresh` re-downloads the TOI table, `--top N` changes the shortlist length.
The first run downloads the TOI table from the NASA Exoplanet Archive into `data/` (not committed).

## Pipeline (week 2-3 deliverable)
- `src/data.py`: downloads the TOI table and splits it. Only rows with `toi_created` before 2026-09-01 are used for training and validation. Labeled rows (CP/KP = planet, FP/FA = not a planet) are split by date: created before 2023 is train, 2023 onwards is validation. PC, APC and blank rows form the unresolved pool. Rows created after the cutoff are kept aside for the final check.
- `src/features.py`: the list of input columns. `tfopwg_disp` is the label and is never a feature, and the uncertainty columns are left out on purpose (see the comments in the file).
- `src/baseline.py`: the naive baseline. A majority-class predictor (always guesses the most common training label) scored on the validation slice, then a random shortlist from the unresolved pool, since a constant score cannot rank anything. The real predictors come in the later weeks.

## Known weaknesses of the baseline
- It ignores every feature, so it never finds a planet (precision and recall are 0 on the validation slice) and its shortlist is random by design. That is the point: it is the floor the real models have to beat.
- The ranking only uses plausibility. The habitability / value part and the observation budget are not added yet.
- Missing values are filled with the training median. Many unresolved candidates have no orbital period, which will matter once the models actually use the features.
