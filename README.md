# navel-adaptive-greetings

Official implementation of the paper:  
**Learning Robotic Greeting Behaviors: A Study of Environmental Context in Hotel Hospitality**

Authors: Haohua Dong, Filipa Correia, Joana Campos

Preprint: 

This repository contains the implementation and analysis for an autonomous social robot concierge deployed in real-world hotel environments. The system uses a Multi-Armed Bandit (MAB) learning algorithm to adapt its greeting behaviors.



## Overview
Robotic greetings must be context-sensitive; what is welcoming in a vibrant lounge may be intrusive in a quiet business lobby. This project deploys the **Navel** robot platform to investigate how environmental
### Key Features
* **Adaptive Greetings:** Implements six multi-modal greeting strategies (gaze, wave, approach, speak) based on Kendon’s framework.
* **Reinforcement Learning:** Utilizes a sliding-window **Upper Confidence Bound (UCB)** algorithm to handle non-stationary social environments.
* **LLM Integration:** Features an LLM-backed conversation process for answering hotel-related queries.
* **Multi-Modal Sensing:** Real-time feedback processing of social signals such as gaze, proximity, smiles, and speech.

## Repository Structure
```plaintext
├── Analysis/
│   ├── SPSS/                  # SPSS analysis data
│   └── Notebooks/             # Jupyter Notebooks for data visualization
├── Data/
│   ├── MAB_data_sliding_UCB.csv                     # Global interaction data
│   ├── MAB_data_sliding_UCB_Hotel_1.csv             # Interaction data from Hotel #1
│   ├── MAB_data_sliding_UCB_Hotel_2.csv             # Interaction data from Hotel #2 
│   ├── conversation_data.csv  # LLM dialogue logs
├── src/
│   ├── behavior_model.py      # Core logic for robot behaviors
│   ├── facial_recognition.py  # Robot camera pipeline (smile/gaze detection)
│   ├── greeting.py            # Main function (Greeting + Conversation)
│   └── mab_greeting_UCB.py    # Sliding-window UCB implementation
├── README.md
```
### Study Context
The system was deployed for five consecutive weekdays in two distinct environments within the same metropolitan area:
* Hotel #1 (Traditional): Warm, socially inviting, and culturally oriented.
* Hotel #2 (Sport-Themed): Boutique, athletic identity, and more reserved guest culture.

This study explores how these distinct social spaces require different greeting policies and investigate computational methodologies and privacy-preserving interaction data to uncover different social contexts and user profiles.

### Citation
If you use this code or data in your research, please cite our paper:
```bibtex
@inproceedings{anonymous2026learning,
  title={Learning Robotic Greeting Behaviors: A Study of Environmental Context in Hotel Hospitality},
  author={Haohua Dong, Filipa Correia, Joana Campos},
  booktitle={Under Review},
  year={}
}
```
