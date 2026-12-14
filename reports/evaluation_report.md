# AI-Based Intrusion Detection System for Analyzing Network Traffic Anomalies

## 1. Project Overview

The project develops a machine-learning-based Intrusion Detection System (IDS) to identify normal and malicious network traffic. It combines supervised learning and unsupervised anomaly detection to improve attack detection.

## 2. Dataset

The project uses the NSL-KDD benchmark dataset.

- Training records: 125,973
- Testing records: 22,544
- Input features after preprocessing: 122
- Target classes: Normal and Attack

The dataset is processed offline. This implementation does not currently perform live network traffic monitoring.

## 3. Models Implemented

### Random Forest
A supervised machine learning algorithm trained using labelled network traffic.

### Isolation Forest
An unsupervised anomaly detection algorithm trained using normal network traffic to identify unusual patterns.

### Hybrid Model
Combines Random Forest and Isolation Forest predictions using an OR strategy. Traffic is classified as an attack if either model detects it.

## 4. Official Test Dataset Results

| Model | Accuracy | Attack Recall | F1 Score |
|---|---:|---:|---:|
| Improved Random Forest | 77.68% | 62.83% | 76.22% |
| Isolation Forest | 78.92% | 65.67% | 78.00% |
| Hybrid Model | 82.72% | 73.12% | 82.81% |

The Hybrid Model achieved the highest accuracy, attack recall and F1 score in this comparison.

It detected more attacks but also generated more false positives than the individual models.

## 5. Held-Out Attack Category Validation

A separate experiment held out five attack categories from model training:

- back
- ipsweep
- nmap
- satan
- warezclient

| Model | Accuracy | Attack Recall |
|---|---:|---:|
| Random Forest | 69.13% | 29.80% |
| Isolation Forest | 80.72% | 60.47% |
| Hybrid OR | 82.00% | 63.36% |

The Hybrid Model detected 63.36% of held-out attack records in this experiment.

This suggests that combining supervised classification with anomaly detection can help identify attack categories not used as labelled attack examples during training.

## 6. Evaluation Graphs

The following graphs are saved in the reports folder:

1. model_accuracy_comparison.png
2. attack_recall_comparison.png
3. missed_attacks_comparison.png

These graphs compare the three models using the official test dataset.

## 7. Limitations

- The system currently evaluates offline benchmark data rather than live network traffic.
- Some unseen attack categories remain difficult to detect.
- The OR strategy increases false positives.
- Results on benchmark datasets may differ from real-world network performance.
- Further testing is required on additional datasets and real network traffic.

## 8. Future Enhancements

- Develop a Streamlit-based monitoring dashboard.
- Add a rule-based signature detection component.
- Explore additional machine learning algorithms.
- Improve detection of previously unseen attacks.
- Investigate live network traffic integration.
- Add alerts and detailed attack reports.

## 9. Conclusion

The project demonstrates the use of supervised and unsupervised machine learning techniques for network intrusion detection.

The Hybrid Model achieved 82.72% accuracy and 73.12% attack recall on the official test dataset. In the separate held-out category experiment, it achieved 63.36% attack recall.

These results demonstrate the potential benefits of combining classification and anomaly detection, while also highlighting the need for further improvements in detecting unfamiliar attacks.