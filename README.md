# Passerine Predictions: Predicting Songbird Signal Choice with Random Forest Classification
CPSC 4990 Independent Study Final Written Report, Winter 2026  

Student: John S. Anvik ID # 001224816  

Supervisors: Dr. John Zhang, Dr. David Logue  

Supervised machine learning algorithms use labeled data to make predictions about new, unlabeled observations. Typically, models are trained on a majority subset of the data, called the training set, to detect underlying patterns in input features that will most likely lead to certain values of each output class label. The model is then asked to predict the class of the remainder of the data, known as the testing set, and model accuracy is assessed based on how accurately the model predicts the class of these heretofore unseen observations. In addition to making predictions, certain more explainable model architectures can be analyzed to understand how input attributes effect model predictions, which facilitates understanding of the modelled process. This project uses Random Forest Classification to predict song choice in a species of songbirds and to understand song choice behaviour in songbirds.

# Problem Description

In many songbirds with learned repertoires of discrete song types, song choice is not random, but can be influenced by nearby conspecifics as well as an individual’s own previous song choices (Catchpole & Slater, 2018, Hedley, 2016, Logue, 2021). To study song choice from a network perspective, Logue et al. (2026) recorded Adelaide’s warblers’ songs during the dawn chorus. They found that individuals choose a song type that a nearby neighbour sang (known as song type matching) more frequently than would be expected by chance, and that they were more likely to match nearby neighbours than more distant neighbours. They concluded that this matching behaviour mediates social interactions among males. Different types of temporal correlations in song types were also observed, including different males singing the same song type around the same time, individual males singing different song types around the same time, and different males tended to sing different song types around the same time These correlations support the claim that song choice is not random, suggesting that classification models may be able to predict a warbler’s next song choice based on the song types it and its neighbours have recently sung.

To better understand the function of song type repertoires and the mechanisms influencing song type choice, this project uses the same Adelaide’s warbler dataset to train supervised machine learning classification models to predict song choice during the dawn chorus. By analyzing the input features of models that accurately predict a warbler’s next song, we hope to discover how an individual’s own songs and those of its neighbours influence song type choice.

This work was completed by John S. Anvik as an independent study under the supervision of Dr. John Zhang (Department of Mathematics and Computer Science) and Dr. David Logue (Department of Psychology). It builds on work completed during the Fall 2025 semester (Anvik, 2025). That study showed that models with inputs that sequentially described neighbours’ song types did not predict the next song type as accurately as those with inputs describing what songs a warbler heard from its neighbours since it last sang. Additionally, models involving neighbours’ song choice were not substantially more accurate than models that only included a warbler’s own previous song types, suggesting that the song type correlations between males are not accurately captured by any of our models’ input features.

This project extends the previous semester’s work. Advances include a larger sample size (11 birds instead of 2), additional model input feature engineering designed to capture neighbours’ influence on song choice, and additional visualization and analysis of model results. Project code and documents are stored on the public GitHub repository jsanvik/birdsong, and the repository’s branches and commit history make clear what work has been completed during this semester’s independent study (Anvik, 2026).

We predicted that models predicting song choice of birds with larger repertoires would be less accurate. Since song type matching decreases with distance (Logue et al, 2026), and based on findings from the previous semester’s project (Anvik, 2025), we predicted that model accuracy will increase when model inputs accurately reflect neighbours’ influence on song choice, but also that this increase will be less for birds geographically farther from their neighbours, such as those in the more spread out Centre neighbourhood.

# Methodology

## Dataset

Project data were recorded from eleven male Adelaide’s warblers during the dawn chorus over fourteen days between April 25 and May 24, 2022. Six males with nearby territories (designated as one “neighbourhood”, see figure 1) were recorded simultaneously during a given morning’s dawn chorus. These recordings were scored, assigned song types universal to the individuals in the study sample (Universal Song Types, or UST), and combined with other data, including timestamps, location data, and acoustic parameters, to create the dataset (see Table 1).

Table 1. Sample of the provided dataset.

| **ID** | **DateTime** | **time\_rel\_sunrise** | **UST** | **IST** | **neighbourhood** | **Lat** | **Lon** | **ID** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **<chr>** | **<dttm>** | **<dbl>** | **<dbl>** | **<chr>** | **<chr>** | **<dbl>** | **<dbl>** | **<chr>** |
| DgTbO | 5/13/2022 5:11 | \-2690 | NA | NA | north | NA | NA | DgTbO |
| DgTbO | 5/13/2022 5:24 | \-1935.69 | 25 | DgTbO\_13 | north | 17.98047 | \- 67.1649 | DgTbO |
| DgTbO | 5/13/2022 5:24 | \-1909.82 | 20 | DgTbO\_1 | north | 17.98047 | \- 67.1649 | DgTbO |
| DgTbO | 5/13/2022 5:24 | \-1901.67 | 1 | DgTbO\_6 | north | 17.98047 | \- 67.1649 | DgTbO |

![](images/image-001.jpg)

**Figure 1.** Territories of each male in the dataset are grouped into neighbourhoods, indicated by the outline colours. Territory colours correspond to assigned “neighbourhoods”, including the North (red) and Centre (blue and green) neighbourhoods modelled in this project. The male in the purple-outlined territory (“DgTbO”) belongs to both the north and centre neighbourhoods.

11 males from the dataset were selected for modelling. These 11 males were designated as belonging to one of two “neighbourhoods” of territories close to each other that were recorded at the same time. One male, DgTbO, was recorded with both the north and centre neighbourhoods. For a given model, we used the term “focal male” to refer to the male whose song choice the model was trying to predict, and the term “neighbour” to refer to any other bird in his neighbourhood.

Individuals have different repertoire sizes, defined as the number of distinct song types they sang (Table 2).

Table 2. Focal Males

| Neighbourhood | Male | Repertoire size (song types) | Nearest neighbour (m) | Farthest neighbour (m) | Mean distance from neighbour (m) |
| --- | --- | --- | --- | --- | --- |
| North (65 Total Song Types) | 1\. LbOW | 18 | YKY (48.9m) | RbDgY (92.4 m) | 67.4 m |
| | 2\. RbDgY | 21 | YKY (48.5m) | DgTbO (155.1 m) | 97.7 m |
| | 3\. YKY | 29 | RbDgY (48.5 m) | DgTbO (113.3 m) | 69.8 m |
| | 4\. TbTbLg | 19 | YKY (50.6 m) | RRO (125.9 m) | 85.1 m |
| | 5\. DgTbO | 28 |  |  |  |
| | 6\. RRO | 19 | LbOW (64.6 m) | RbDgY(128.0 m) | 98.4 m |
| Centre (77 Total Song Types) | 1\. TbWY | 17 | KRDg (55.9 m) | OPR (148.7 m) | 116.8 m |
| | 2\. KRDg | 26 | TbWY (55.9 m) | OPR (183.9 m) | 101.9 m |
| | 3\. OPR | 21 | TbWY (148.7 m) | DgTbO (274.3 m) | 214.6 m |
| | 4\. WLpTb | 21 | KRDg (86.9 m) | OPR (204.6 m) | 139.7 m |
| | 5\. KLgK | 19 | DgTbO (41.1 m) | OPR (261.4 m) | 131.3 m |
| | 6\. DgTbO | 28 |  |  |  |

## Feature Engineering

Data preprocessing and analysis were conducted in R (R Core Team, 2017) using the _Tidyverse_ (Wickham et al., 2019) packages. We further processed the data to engineer features that described the recent history of songs relative to each song. These features were designed with the goal of accurately representing the influence of a male’s own songs and the song type choices of its neighbours on its next song choice, to be used as model inputs. A separate dataset was created for each focal male, and each modelling attempt using a given set of inputs was trained on these inputs for all 11 males.

The following features were created:

**First Last songs:** The song type of the last song that the focal bird and each neighbour sang

**Second last songs:** The song type of the song that the focal bird and each neighbour sang before their last song

**Time since first and second last songs:** The amount of time that has passed since the focal bird and each neighbour sang their first and second last songs.

**Song types heard since last own song:** for each song type, the number of songs of that type the focal male has heard since its last song. Song types outside a focal male’s repertoire were set to 0.

**Song types heard in last 60 seconds:** for each song type, the number of songs of that type the focal male has heard in the last 60 seconds (not counting its own songs).

**Attention:** This feature was created with the idea that a focal male may only be “paying attention” to one of its neighbours. For each of a focal male’s neighbours, this feature measures the Dice-Sorensen coefficient (Dice, 1945, Sorensen, 1948) between all songs sung in the last 60 seconds, using the following formula:

s = 2c/(r1 + r2)

where s is the “attention” value, c is the number of song types that were sung by both the

focal male and a given neighbour in the last 60 seconds, r1 and r2 are the number of song types sung by the focal male and neighbour in the last 60 seconds, respectively. A window of 60 seconds was chosen because it is an arbitrary, round value, that was expected to capture recent influence on the focal bird’s song type choice.

**Attention target:** Which of the focal male’s neighbours has the highest Attention value?

This is taken to be the neighbour that the focal male is “paying attention to”

**Song types heard from attention target:** for each song type, the number of songs of that type the focal male has heard from its attention target in the last 60 seconds

**Song types heard from all other neighbours:** for each song type, the number of songs of that type has the focal male has heard from all neighbours who are not its attention target in the last 60 seconds

The attention, attention target, song types heard from attention target, and song types heard from all other neighbours’ attributes were also all calculated using a 30-second window.

**Most common song:** For each neighbour, the song type of the song it sang most often in the last 60 seconds.

**Second most common song:** For each neighbour, the song type of the song it sang most often aside from the most common song in the last 60 seconds.

## Modelling

To allow the models to detect underlying patterns in the data, but still preserve a sufficient quantity for model evaluation, models were trained using a 70-30 train-test split; 70% of the data was used to train the models, and 30% used to assess model accuracy. This train/test split was stratified using the response variable (focal male’s song type), but due to heavy imbalance in the response class (a few song types for each focal male had few observations, as little as one) this stratification did not completely ensure that every song type ended up in both the train and test sets.

Random forests were selected as the model architecture mainly for their combination of high accuracy and high interpretability, non-parametric nature, generalizability, and effectiveness on categorical predictors. These random forests used the _rand\_forest()_ method from the _tidymodels_ R package with the _ranger_ engine from the _ranger_ R package (Wright & Ziegler, 2017). Each random forest used 1000 trees. Gini impurity reduction was the chosen criterion to select splitting attributes. The hyperparameters _mtry_ (number of randomly sampled variables for each tree in the forest) and _min\_n_ (Minimum number of samples required to split) were tuned using 5-fold cross-validation.

Initial Full-Class models predicted a male’s next song from the focal male’s entire recorded repertoire (between 18 and 28 classes). Since predicting from such a large number of classes can be difficult, and the number of samples of each song type is heavily imbalanced, we also trained classification models to predict a reduced subset of the focal male’s songs consisting of the song types with the most samples. Though these Reduced-Class models are more limited and do not fully describe song choice, they do allow exploration of the suitability of ML classification to a reduced form of the problem.

### Full-Class Models

Using the input features described earlier, the following full class models were trained:

**Baseline Classifier:** These are null models that always predict the most common song type in the focal male's repertoire. We will use them as a baseline against which to compare other models’ accuracy.

**Own Song History:** These models test how well we can predict a focal male’s last song using only its own song history. They do not consider neighbours’ songs. They have four input features: the focal male’s first and second last songs, and time since the focal male’s first and second last songs.

**Own Last Songs:** These are like the Own Song History models without the latency variables time since own last song and time since second last song.

**Last Song from Each Neighbour:** These models add neighbours’ songs to the Own Song History models. Input features are the first and second last songs from the focal male and all of its neighbours (the other five males in the neighbourhod), as well as the time since all these first and second last songs.

**All songs since last own song:** Model input features are the focal male’s first and second last songs, time since these songs, and counts of all song types heard since last own song.

**All songs in last 60 seconds:** Model input features are the focal male’s first and second last songs, time since these songs, and counts of all song types heard since in the last 60 seconds.

**Attention 60s:** These models add to the All Songs in Last 60 seconds model by using as inputs the count of each song type heard in the last 60 seconds from the focal male’s attention target (as described under data preprocessing), as well as the total count of each song type from all other neighbours. The name of the attention target, as well as the focal male’s first and second last songs and time since those songs, was also included as a model input.

**Attention 30s:** Like the Attention 60s models but using a shorter time window (30 seconds).

**Most Common Songs:** These models use for inputs the first and second most common song of each neighbour in the last 60 seconds, as well as the focal male’s own song history.

Feature importance, which ranks model input features by their contribution to gini impurity reduction, was also calculated for all models. Since gini impurity reduction is used as a splitting criterion for the random forest models, this approach describes how much each attribute contributed to model predictions. Feature importance graphs were created using the _vip_ R package (Greenwell & Boehmke, 2020).

### Reduced-Class Models

To address the difficulty of predicting between such a large number of classes, a pilot was conducted to test model accuracy on a reduced subset of song type classes. The “All songs since last own song” models were chosen for this pilot because they were the best performing models from last semester’s work that included neighbours’ songs in model inputs. Models were trained on two reduced subsets of each focal male’s repertoire:

1. **N > 30:** All song types with more than 30 samples
2. **Top 5 Classes:** Each focal male’s 5 song types with the most recorded samples

Baseline classifier accuracy (the accuracy of a model that always predicts the most common song type) was also calculated for these reduced subsets.

# Results

## Full Class Models

On average, all ML models outperformed the Baseline models, which had an average accuracy of The most accurate models were the Own Last Songs and Own Song History models, with mean accuracies of 30% and 29% across all 11 birds modeled. The Most Common Songs model also had a mean accuracy of 29%, but with a much wider distribution of accuracies. The Attention and Attention 30s models performed the wirst, with mean accuracies of 20% and 23%, respectively. Model accuracies are shown in figures 2 and 3.

![](images/image-002.jpg)

Figure 2 Model Accuracies

![](images/image-003.jpg)

Figure 3 Model Accuracy Distribution

Out of all the focal males, models for OPR consistently performed most accurately, with a mean model accuracy of 40%, followed by TbWY at 37%. Models for LbOW performed the least well with an average of 20% accuracy. There did not appear to be a strong association between repertoire size and model accuracy (see figure 4), but birds farther apart from their neighbours tended to result in better model performance. For example, OPR did not have any close neighbours, while LbOW had several.

![](images/image-004.jpg)

Figure 4 Repertoire Size vs Model Accuracy

In all models that used them as input features, the Own Song History model parameters (focal male’s first and second last songs, and time since these songs) had the highest feature importance..

## Reduced Class Models

The Reduced Class model pilot was conducted using the same model inputs as the All Songs Since Last Own Song models. Training models only on songs with greater than 30 samples resulted in increased model accuracy, the highest being OPR’s model, which increased from 28% to 53%. When classes were further removed from model training and testing data to only include the 5 classes with the most samples, model accuracy improved further for all models but WLpTb’s, which decreased slightly. The highest model accuracy achieved from this dataset was 68% from KRDg’s model. Figure 5 compares the accuracies of models trained on the full dataset and two reduced data subsets.

![](images/image-005.jpg)![](images/image-006.jpg)

Figure 5. Reduced Class Pilot Model Accuracies Figure 6. Accuracy Differences from Baseline

All models showed improved accuracy from their sample’s baseline classifier. While both the N > 30 and Top 5 Classes samples offered a greater improvement above their respective baseline than models trained on the full dataset, the distribution of the improvement was not substantially different between the two reduced dataset models (see figure 6).

# Discussion

## Current model inputs do not accurately capture neighbours’ influence

Given that the Own Song History and Last Own Songs models were the most accurate overall reaffirms the conclusion that a warbler’s song choice is influenced by his most recent songs, and that his next song can be predicted to a certain degree of accuracy based on these songs alone. However, the accuracy of these models still leaves much room for improvement. Features accurately describing neighbours’ songs influence on song choice are required to increase model accuracy.

The input features we engineered involving neighbours’ songs all resulted in models that rarely performed better than the Own Song History and Own Last Songs models. This implies that model input features describing neighbours’ influence do not accurately represent neighbours’ influence on song choice, an idea further supported by the fact that nearly every model had the Own Song History parameters as the features with the highest importance. While many of the Most Common Songs models performed about as well as the corresponding Own Last Songs models, their features with the highest importance are still the same parameters as the Own Song History models, and these parameters had the highest importance by a larger margin.

Some conclusions can be drawn from the failure of model inputs involving neighbours’ songs to produce accurate predictions. For instance, the Attention models relied on the assumptions that an individual’s attention is most likely to be on the neighbour with whom it recently shared the most songs, and that this neighbours’ songs would have the strongest influence on the focal male’s song choice. The failure of these models to produce accurate predictions may indicate that one or more of these assumptions is incorrect.

The Most Common Songs models performed no better than the Own Song History models, which may lead to the conclusion that the songs heard most often from neighbours in the last 60 seconds are not necessarily preferred for matching. This hypothesis could be tested further with additional models that use different time windows or focus only on songs from the closest neighbours.

This semester’s results may cast doubt on certain conclusions drawn from models trained last semester. When trained on only two focal males in the Fall 2025 semester, the All Songs Since Last Own Song models performed consistently better than the Last Songs from Each Neighbour models (Anvik, 2025). However, based on results of the models trained on a larger sample of focal males in Winter 2026, this conclusion seems less clear-cut, as the resulting accuracy distributions appear to overlap much more closely.

## Neighbours’ influence declines with distance

Models of focal males further apart from their neighbours tended to perform better. This is particularly evident in the case of the most isolated bird, OPR, whose model accuracies sometimes exceeded 50%. It has previously been shown that song matching declines with distance (Logue et al., 2026), so if our models are not accurately capturing neighbours’ influence, it can reasonably be concluded that these models are more accurate for more isolated focal males because they are not influenced as significantly by their neighbours.

## Reducing prediction classes improves model accuracy

When models had fewer classes to choose from, they predicted more accurately, in part because expected accuracy given random choice is higher between fewer classes. Though both reduced subsets resulted in higher accuracy compared to their respective baseline classifier, the distribution of these accuracy differences did not differ substantially between subsets. This may be a result of the varying number of song types each focal male’s model had to choose from and the varying sample sizes of those classes.

However, removing song types from the response of our sample does decrease the ability of these models to explain song repertoires and song selection. This pilot on a simplified version of the dataset illustrates that machine learning classification can more accurately predict song choice and could be a good fit for this problem. To better understand this effect, future project work could explore how models with other inputs perform on these reduced class datasets.

Though this reduced class pilot explores the feasibility of Machine Learning classification on our dataset, final models will best explain song selection should include the full dataset to properly explain the behaviour. One potential exception is the songs with the fewest samples that do not have enough occurrences to appear in both the training and testing dataset. These song types cannot be predicted, as the models have either never seen these classes or have no observations with which to test model accuracy. It may be prudent to permanently remove them from the final modelling dataset.

## Next Steps

A primary goal of this project was to engineer input features involving neighbours’ songs that would result in better predictions, so these features could reveal an underlying pattern in a warbler’s song choice. Unfortunately, current feature engineering attempts do not achieve this goal. The main focus of future project work will be to continue to look for ways to better engineer neighbours’ songs that are more representative of how these songs influence the focal male’s song choice.

Since we have concluded that neighbours’ influence declines with distance, one way to improve these input features would be to only consider neighbours’ songs from the focal male’s closest neighbours. This could be done by using songs from only the n closest neighbours, or by only considering songs from neighbours within a certain distance.

Certain model input features counted a number of warblers’ songs within a certain time window prior to the song whose type we are trying to predict. In most cases a window of 60 seconds was used, though in others, such as the attention models, other window sizes were also used. For some of these features, shorter or longer time windows might yield more promising results.

Models predicting OPR’s songs consistently had particularly high accuracy, as its isolation resulted in minimal influence from neighbours and current models do not accurately incorporate neighbours’ influence. Since a primary goal of this project is to understand neighbours’ influence on song selection, OPR will be left out of future analyses, as its’ models do not yield insights on the influence of neighbours’ songs.

Along with the focal male’s most recent songs, time since the focal male’s most recent songs consistently appeared as an important predicter in the majority of models, sometimes more important than the songs themselves. Further investigation should be undertaken as to whether the duration of these delays really does influence song choice or if they are potential confounding variables.

Upsampling or downsampling of song type observations could further address response class imbalance. Upsampling repeats samples of an underrepresented class, and downsampling removes samples from an overrepresented class, with the goal of having a more equal number of observations of each class. Upsampling would be preferable to downsampling in order to preserve a sufficient quantity of training and testing data, but may also introduce bias into the dataset. Songs with very few samples such that they cannot be adequately represented in both the training and testing set may need to be removed from the dataset entirely.

If further exploration into the reduced class pilot is desired, the reduced song type datasets should be used to train other model types, to see if similar performance increases are observed and have a larger set of results to assess.

An ensemble machine learning method known as hierarchical ensemble classification (Alshdaifat, 2015) may help address the large number of song type class labels and class imbalance. By classifying song types into categories, training a classification model to classify songs into one of these categories, and then training smaller models only on songs from that category, predictions can be made based on patterns in these smaller categories not readily apparent in the full dataset. While Adelaide’s Warblers’ song types have no readily evident grouping into discrete categories, grouping songs into categories based on a similar number of samples may help solve the class imbalance issues inherent in the dataset. This could be combined with up- or down-sampling within a category to further balance the response class. However, this approach could also be challenging as reducing the dataset into smaller subsets may not leave large enough datasets to allow for sufficient predictive power.

## Conclusion

Using more focal males and model types than previously studied, this project re-affirms findings that song choice is influenced by the songs a warbler has previously sung, and that neighbours’ influence increases as distance between neighbours decreases, but a modelling approach that predicts a focal male’s song more accurately based on neighbour song types has not yet been developed. If further feature engineering using neighbours’ songs results in more accurate models, better understanding of Adelaide’s Warblers’ song type choice and song repertoires could be obtained. Data selection, preprocessing, and modelling techniques may also increase model accuracy and help support these results.

**Generative AI use disclosure:** Generative AI **was not used to write** any part of the project proposal or report, except for minor corrections in citation formatting. Generative AI tools, including Google Gemini, Perplexity AI, and ChatGPT, **were used for some project coding assistance**, including providing generic examples of new data processing tasks, which were adapted by the student to apply to specific parts of the project. These tools were also used for code troubleshooting assistance. This assistance helped the student to focus their time and effort on learning machine learning concepts and on answering research questions instead of on time consuming or tedious coding tasks, as well as to learn new coding syntax, functions, data structures, and libraries in R programming. The student is ultimately responsible for all code and project work submitted, and should be able to explain the use of all project code.

# References

Alshdaifat, E. (2015). _Hierarchical ensemble classification: Towards the classification of data collections that feature large numbers of class labels_ \[Doctoral dissertation, University of Liverpool\].

Anvik, J. S. (2025). _Avian algorithms: Using Machine Learning to Understand Songbird Repertoires._

Anvik, J.S. (2026). _Birdsong_ \[Source code\]. GitHub. https://github.com/jsanvik/birdsong

Catchpole, C., & Slater, P. J. B. (2018). _Bird song: Biological themes and variations_. Cambridge University Press.

Dice, L. R. (1945b). Measures of the amount of ecologic association between species. _Ecology_, 26(3), 297–302. https://doi.org/10.2307/1932409

Greenwell BM & Boehmke B. C. (2020). Variable importance plots—an introduction to the vip package.” _The R Journal_, 12(1), 343–366.

Hedley, R. W. (2016). Composition and sequential organization of song repertoires in Cassin’s vireo (Vireo cassinii). _Journal of Ornithology, 157_(1), 13–22. [https://doi.org/10.1007/s10336-015-1238-x](https://doi.org/10.1007/s10336-015-1238-x)

Kuhn, M., & Wickham, H. (2020). Tidymodels: A collection of packages for modeling and machine learning using tidyverse principles. [https://www.tidymodels.org](https://www.tidymodels.org/)

Logue, D. M. (2021). Countersinging in birds. In M. Naguib, L. Barrett, S. D. Healy, J. Podos, L. W. Simmons, & M. Zuk (Eds.), _Advances in the study of behavior_ (Vol. 53, pp. 1–61). Academic Press. [https://doi.org/10.1016/bs.asb.2021.03.001](https://doi.org/10.1016/bs.asb.2021.03.001)

Logue, D. M., Vazquez-Cardona, J., Huang, S., Petkau, H. R., Castaño, K. V., Rodríguez-Rivera, K. X., Sosa-Negrón, P., Patel, J. D., Lamisa, Ogundimu, O., Nelson, J., Mooney, R., & Bonnell, T. R. (2026). _Song type sharing, song type matching and collective themes in a dawn chorus communication network_. Animal Behaviour. https://doi.org/10.1016/j.anbehav.2026.123524

R Core Team (2017). R: A language and environment for statistical computing. R Foundation for Statistical Computing. [https://www.R-project.org/.](https://www.r-project.org/)

Sørensen, T. (1948) A method of establishing groups of equal amplitude in plant sociology based on similarity of species and its application to analyses of the vegetation on Danish commons. _Kongelige Danske Videnskabernes Selskab_, 5, 1-34.

Wickham, H., Averick, M., Bryan, J., Chang, W., McGowan, L. D., François, R., Grolemund,

G., Hayes, A., Henry, L., Hester, J., Kuhn, M., Pedersen, T. L., Miller, E., Bache, S. M.,

Müller, K., Ooms, J., Robinson, D., Seidel, D. P., Spinu, V., Takahashi, K., Vaughan, D., Wilke, C., Woo, K., & Yutani, H. (2019). Welcome to the tidyverse. _Journal of Open Source Software_, 4(43), 1686. [doi:10.21105/joss.01686.](https://doi.org/10.21105/joss.01686)

Wright, M.N. & Ziegler, A. (2017). Ranger: A fast implementation of random forests for high dimensional data in C++ and R. _Journal of Statistical Software_, **77**(1), 1–17. [doi:10.18637/jss.v077.i01.](https://doi.org/10.18637/jss.v077.i01)
