from attacked_episode_runner import runner



env_name = "world_comm"      #  "tag" , "multiwalker" , "world_comm" , "pistonball"
N_episode = 500
tracker_train = False
attack = "ACT"       # "ACT", "random", "None", "grad", "DYN"
normality_metric = "cusum"         # "cusum" , "window"

#single run:
runner(env_name, N_episode, tracker_train, attack, normality_metric)

#training tracker:
#runner(env_name, N_episode, tracker_train=True, attack="None", normality_metric="window")