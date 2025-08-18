# PGC_Adversarial_Detection_Continuous
Detection of adversarial attacks in the continuous action space MARL

# How to Use This Code

* To run an experiment, run `run.py`. After running that, the results will be saved in `data.json`.

* The trained models are saved in “src/Trained Models” (the “predictors” in the paper are referred to as “trackers” in the code).

* To train a new attack model use `train_attack.py`.

## In `run.py`:
* You can change the number of episodes and the environment with `N_episode` and `env_name`, respectively.
* Attack type can be set by `attack`.
* For training a new predictor, set `tracker_train = False` and `attack=None`

## In `attacked_episode_runner`:
* `checkpoint_path`, `tracker_load_adr`, and `attack_checkpoint_path` are the addresses of MARL policy, predictor model and the attack policy, respectively.
* “complete_Gaussian” refers to PGC in the paper, and “Gaussian” refers to IPGC.


