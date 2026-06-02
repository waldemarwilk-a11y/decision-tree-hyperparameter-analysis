# Decision Tree Classification Analysis

Machine Learning project focused on building and evaluating a Decision Tree classifier using the Zoo dataset.

The project investigates how model configuration influences classification performance and demonstrates the impact of hyperparameter tuning on predictive accuracy.

---

## Overview

Decision Trees are widely used classification algorithms due to their interpretability and ability to model non-linear decision boundaries.

The objective of this project was to:

- build a Decision Tree classification model,
- evaluate its predictive performance,
- analyze the influence of selected hyperparameters,
- identify the configuration that produces the best results.

The analysis was performed using the Zoo dataset containing information about animal characteristics and species categories.

---

## Dataset

The Zoo dataset contains a collection of animals described by a set of binary and numerical attributes.

Example features include:

- hair
- feathers
- eggs
- milk
- airborne
- aquatic
- predator
- legs
- tail
- domestic
- catsize

The target variable represents the animal class.

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

## Methodology

A Decision Tree classifier was trained and evaluated using multiple hyperparameter configurations.

The analysis focused on parameters responsible for:

- tree depth,
- node splitting strategy,
- leaf constraints,
- tree complexity,
- pruning and regularization.

The objective was to determine how these settings affect model performance and generalization capability.

---

## Results

The analysis showed that Decision Tree performance is strongly affected by model complexity and regularization settings.

The highest classification accuracy was achieved using the following configuration:

```python
DecisionTreeClassifier(
    criterion="gini",
    max_depth=8,
    splitter="best",
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=None,
    max_leaf_nodes=None,
    ccp_alpha=0.0,
    min_impurity_decrease=0.0
)
```

### Best Performance

| Metric | Value |
|----------|----------|
| Classification Accuracy | **95.01%** |

---

## Key Findings

- Tree depth had a significant impact on classification performance.
- The `gini` splitting criterion achieved the best overall results.
- Increasing regularization generally reduced model accuracy.
- Smaller leaf and split constraints allowed the model to capture more patterns present in the data.
- Proper hyperparameter tuning improved overall classifier performance and stability.

---

## Visualization

### Classification Accuracy Across Different Hyperparameter Configurations

<img width="533" height="405" alt="Zrzut ekranu 2026-06-02 233405" src="https://github.com/user-attachments/assets/6acdbf3e-d84f-4eba-b53f-428b29004cb3" />

<img width="518" height="425" alt="Zrzut ekranu 2026-06-02 233547" src="https://github.com/user-attachments/assets/5b831585-0b94-4977-8776-9ae915d4f39f" />

<img width="491" height="381" alt="Zrzut ekranu 2026-06-02 233607" src="https://github.com/user-attachments/assets/96d60460-c361-4660-a566-dc7ab5116c94" />


---

## Conclusion

This project demonstrates the importance of hyperparameter tuning in supervised machine learning models.

The experiments showed that even a relatively simple algorithm such as a Decision Tree can achieve strong predictive performance when its configuration is carefully optimized.

The final model achieved **95.01% classification accuracy** on the Zoo dataset.
