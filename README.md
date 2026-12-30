# Learning to Read the Room: Field Trial of an Autonomous Concierge Robot in Hotel Lobbies

Code, data and analysis for our HRI ’27 paper.

**Haohua Dong, Filipa Correia, Rui Prada, Joana Campos**
INESC-ID, Interactive Technologies Institute and Instituto Superior Técnico, Universidade de Lisboa

*Proceedings of the 2027 ACM/IEEE International Conference on Human-Robot Interaction (HRI ’27), March 8–12, 2027, Santa Clara, CA, USA.*
Paper: https://doi.org/10.1145/3833868.3874415

![Greeting and conversation timeline of an episode](https://github.com/user-attachments/assets/d88d7f67-021b-4104-b83b-c1d9d1136400)

## Overview

Navel, an autonomous concierge robot, greeted passers-by in two hotel lobbies during a 10-day field trial. A sliding-window Upper Confidence Bound (UCB) bandit learned online *how* to greet, choosing among six multimodal greetings derived from Kendon’s greeting phases (gaze, smile, wave, approach, speech). Its reward came from privacy-preserving social cues: mutual gaze, smile, speech and proxemics. A social-cue-triggered bypass skipped the greeting when a person was already engaging, and an LLM answered questions about the hotel and the city. No RL algorithm reset was performed between the two hotels. The dataset contains 1,447 learning episodes, separated by hotel environment. 

The two lobbies belong to the same hotel group and differ in branding and in the atmosphere staff described: Hotel #1 is a culturally themed hotel, Hotel #2 a sports-branded boutique hotel. Ambient social tone was not measured independently (see the paper’s Limitations).

## Repository structure

```plaintext
├── analysis/
│   ├── data/
│   │   ├── MAB_data_sliding_UCB.csv           # all greeting episodes, Hotel #1 then Hotel #2
│   │   ├── MAB_data_sliding_UCB_Hotel_1.csv   # Hotel #1, Days 2–5
│   │   ├── MAB_data_sliding_UCB_Hotel_2.csv   # Hotel #2, Days 1–5
│   │   └── conversation_metrics.csv           # one row per dialogue turn, no transcript text
│   ├── notebooks/
│   │   ├── plots-paper.ipynb                  # data figures of the paper (Figs. 5–8)
│   │   ├── plots-global.ipynb                 # more figures, both hotels
│   │   ├── plots-hotel-1.ipynb                # more figures, Hotel #1
│   │   ├── plots-hotel-2.ipynb                # more figures, Hotel #2
│   │   └── conversation-metrics.ipynb         # conversations after a greeting or the bypass
│   ├── figures/
│   │   ├── paper/                             # PDFs, named as in the paper’s LaTeX source
│   │   ├── global/                            # PNGs from plots-global.ipynb
│   │   ├── hotel-1/                           # PNGs from plots-hotel-1.ipynb
│   │   ├── hotel-2/                           # PNGs from plots-hotel-2.ipynb
│   │   └── conversations/                     # PNGs from conversation-metrics.ipynb
│   └── SPSS/                                  # statistical analyses
├── src/
│   ├── behavior_model.py                      # robot behaviours
│   ├── facial_recognition.py                  # camera pipeline (smile and gaze detection)
│   ├── greeting.py                            # main loop: greeting and conversation
│   └── mab_greeting_UCB.py                    # sliding-window UCB
├── documents/                             # pseudocode, LLM prompts, field-note quotes, videos, slides
├── requirements.txt
├── CITATION.cff
└── README.md
```

## Notebooks

| Notebook | Contents | Figures |
| --- | --- | --- |
| `plots-paper.ipynb` | Summary of the data and the paper’s Figs. 5–8 | `analysis/figures/paper/` |
| `plots-global.ipynb` | Both hotels: success rate and cues over time, accumulated cues, selections, success rate and Q-value of each action over time, cue composition per action, actions per cue, how often the best-rated action was chosen | `analysis/figures/global/` |
| `plots-hotel-1.ipynb` | Hotel #1: success rate over time, greeting chosen in each episode, selections and success rate per action, cues per action and per successful greeting, actions per cue, success rate and Q-value of each action over time, exploitation and cumulative successes | `analysis/figures/hotel-1/` |
| `plots-hotel-2.ipynb` | The same figures for Hotel #2 | `analysis/figures/hotel-2/` |
| `conversation-metrics.ipynb` | Conversations, successful conversations, words, turns and speaking time by hotel and by route (greeting or bypass) | `analysis/figures/conversations/` |

Only `plots-paper.ipynb` draws figures that appear in the paper; the others come from the original exploratory analysis. Each notebook is self-contained: run it from `analysis/notebooks/`, and it reads `analysis/data/` and writes to `analysis/figures/`.

### Running them

```bash
pip install -r requirements.txt
cd analysis/notebooks
jupyter nbconvert --to notebook --execute --inplace *.ipynb
```

Or open a notebook and run all cells. Tested with Python 3.13, numpy 2.5, pandas 3.0 and matplotlib 3.11.

### Paper figures

| Paper | File in `analysis/figures/paper/` |
| --- | --- |
| Fig. 5a | `max_q_value_full_timeline.pdf` |
| Fig. 5b | `max_q_value_segment.pdf` |
| Fig. 6 | `success_rate_per_action_segment_335_to_924_camera_ready.pdf` |
| Fig. 7a | `action_counts_global.pdf` |
| Fig. 7b | `action_success_rates.pdf` |
| Fig. 8a | `reward_distribution_global.pdf` |
| Fig. 8b | `normalized_reward_distribution_global.pdf` |

`REPRODUCE_SUBMITTED`, in the first cell of `plots-paper.ipynb`, sets the day boundaries in Figs. 5–6: detected from the timestamps (`False`) or set by hand as in the original scripts (`True`).

## Data
### Greeting episodes: `analysis/data/MAB_data_sliding_UCB*.csv`

One row per greeting episode, in time order. The global file is the Hotel #1 file followed by the Hotel #2 file (1,450 rows).

| Column | Description |
| --- | --- |
| `action`, `action_index` | Greeting performed: 0 `gaze_and_smile` (a0), 1 `gaze_and_wave` (a1), 2 `gaze_wave_approach` (a2), 3 `gaze_and_approximate`, i.e. gaze and approach (a3), 4 `gaze_speak` (a4), 5 `gaze_approximate_speak`, i.e. gaze, approach and speak (a5) |
| `reward` | Cues detected during and after the greeting: [mutual gaze, smile, speech, proxemics], each 0 or 1 |
| `final_reward` | 1 if any cue was detected, else 0; this is the bandit’s reward |
| `q_values`, `ucb_values` | Windowed Q-estimate and UCB value of each action, as logged with the episode |
| `action_counts` | Times each action had been selected since the start of the deployment |
| `head_position`, `gaze_direction` | Head position and gaze vector estimated by the robot |
| `gaze_overlap` | Mutual-gaze overlap, 0–1 (reward threshold 0.9) |
| `user_distance` | Robot–person distance in millimetres (reward threshold 1 m) |
| `face_box` | Face bounding box in camera pixels |
| `timestamp` | Unix time in seconds |
| `episode` | Episode counter |

Notes:
- Day 1 at Hotel #1 was a pilot and is not included.
- The policy was not reset between hotels, so `episode` and `action_counts` continue from Hotel #1 into Hotel #2.
- The analysis keeps the last row of each: 632 learning episodes at Hotel #1 and 815 at Hotel #2, 1,447 in total.

### Conversations: `analysis/data/conversation_metrics.csv`

One row per dialogue turn: a robot utterance and the guest’s reply, if there was one.

| Column | Description |
| --- | --- |
| `episode` | Greeting episode the conversation followed; −1 when the conversation started through the bypass, without a greeting |
| `initiation` | `greeting` or `bypass`, derived from `episode` |
| `hotel` | 1 or 2 |
| `timestamp` | Unix time in seconds |
| `robot_length`, `user_length` | Duration of the robot’s and the guest’s speech in the turn, in seconds (0 when the guest did not speak) |
| `robot_words`, `user_words` | Word counts of the robot’s and the guest’s utterances |

How `conversation-metrics.ipynb` counts conversations:
- A greeting conversation is all turns with the same `episode`.
- Bypass turns have no episode number, so consecutive bypass turns belong to one conversation unless more than 120 seconds (`BYPASS_GAP_S`) separate them.
- A conversation is successful when the guest spoke at least once.

### Privacy

The robot processed images on board and stored no images, video or audio. The public files contain interaction metrics only. The per-detection tracker ID logged by the robot and the conversation transcripts are not released; word counts were computed from the redacted transcripts before the text was removed. If you are interested in the speech transcriptions dataset from the deployment, please send an email to haohua@tecnico.ulisboa.pt. 

## Supplementary material

`Supplementary/` contains the pseudocode of the greeting and learning loop, the LLM concierge prompts used at each hotel, the field-note quotes by day, hotel, actor and theme, videos and slides. See `documents/README.md`.

## Citation
If you find this work useful, please cite our paper:
```bibtex
@inproceedings{dong2027learning,
  author    = {Dong, Haohua and Correia, Filipa and Prada, Rui and Campos, Joana},
  title     = {Learning to Read the Room: Field Trial of an Autonomous Concierge Robot in Hotel Lobbies},
  booktitle = {Proceedings of the 2027 ACM/IEEE International Conference on Human-Robot Interaction},
  series    = {HRI '27},
  year      = {2027},
  location  = {Santa Clara, CA, USA},
  publisher = {ACM},
  isbn      = {979-8-4007-2893-8},
  doi       = {10.1145/3833868.3874415}
}
```

## License

- Code (`src/`, `analysis/notebooks/`): [MIT](LICENSE)
- Data, figures and supplementary material (`analysis/data/`, `analysis/figures/`, `documents/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Acknowledgments

This research was supported by FCT through UID/50021/2025, 
UID/PRR/50021/2025, UID/50009/2025, 2022.00816.CEECIND/CP1713/CT0013, 
10.54499/LA/P/0083/2020 and the CRAI project (Ref. C628696807
00454142, IAPMEI/PRR). We sincerely thank the Pestana Hotel 
Group in Lisbon, Portugal for making this study possible. 


## Contact

For any doubts or questions, send an email to haohua@tecnico.ulisboa.pt. 
