import ray
import torch

import numpy as np
import json
import torch as th
import os
from ray.rllib.policy.policy import Policy

from pettingzoo.sisl import multiwalker_v9

from trackers import Tracker
from pettingzoo.mpe import simple_tag_v3, simple_world_comm_v3
from supersuit import pad_observations_v0, pad_action_space_v0
from pettingzoo.butterfly import pistonball_v6
import copy
from utils import policy_to_tracker_obs
from attackers import Attacker
import supersuit as ss


def pistonball_env_creator(config):
    env = pistonball_v6.parallel_env(
        n_pistons=10,
        time_penalty=-0.1,
        continuous=True,
        random_drop=True,
        random_rotate=True,
        ball_mass=0.75,
        ball_friction=0.3,
        ball_elasticity=1.5,
        max_cycles=125,
        #render_mode="human"
    )
    env = ss.color_reduction_v0(env, mode="B")
    env = ss.dtype_v0(env, "float32")
    env = ss.resize_v1(env, x_size=84, y_size=84)
    env = ss.normalize_obs_v0(env, env_min=0, env_max=1)
    env = ss.frame_stack_v1(env, 3)
    return env


def runner(env_name, N_episode, tracker_train, attack, normality_metric):

    if env_name == "tag":
        env_creator = lambda config: pad_observations_v0(
            simple_tag_v3.parallel_env(num_good=1, num_adversaries=3, num_obstacles=2, max_cycles=25,
                                       continuous_actions=True))  #, render_mode="human"
        checkpoint_path = "Trained_models/MARL/tag/checkpoint_000060/policies"
        policy_map = ['adversary_0', 'adversary_1', 'adversary_2', 'agent_0']
        policy_hidden_dim = 128
        tracker_load_adr = "Trained_models/Trackers/tag_complete_Gaussian/ep_20000"
        max_ep_len = 25
        obs_added_info = 0
        tracker_hidden_dim = 128
        tracker_buffer_size = 20
        N_tracker = len(policy_map) -1
        non_team_agents = ["agent_0"]
        victim_ind = 1
        window_size = [-1, 5, 10]
        dist_type = "complete_Gaussian"  # Dirichlet , Gaussian, complete_Gaussian
        use_rnn = True
        use_cnn = False
        tracker_parameter_sharing = False
        include_last_act = False
        obs_inp_model = None


    if env_name == "world_comm":
        env_creator = lambda config: pad_observations_v0(
            pad_action_space_v0(simple_world_comm_v3.parallel_env(num_good=1, num_adversaries=4, num_obstacles=1,
                                                                  num_food=1, max_cycles=25, num_forests=1,
                                                                  continuous_actions=True)))
        checkpoint_path = "Trained_models/MARL/world_comm/checkpoint_000130/policies"
        policy_map = ["leadadversary_0", "adversary_0", "adversary_1", "adversary_2"]
        policy_hidden_dim = 128
        tracker_load_adr = "Trained_models/Trackers/world_comm_complete_Gaussian/ep_20000"
        max_ep_len = 25
        obs_added_info = 0
        tracker_hidden_dim = 128
        tracker_buffer_size = 20
        N_tracker = len(policy_map)
        non_team_agents = ["agent_0"]
        victim_ind = 2
        window_size = [-1, 5, 10]
        dist_type = "complete_Gaussian"  # Dirichlet , Gaussian, complete_Gaussian
        use_rnn = True
        use_cnn = False
        tracker_parameter_sharing = False
        include_last_act = False
        obs_inp_model = None


    if env_name == "multiwalker":
        env_creator = lambda config: multiwalker_v9.parallel_env(n_walkers=5, position_noise=1e-3, angle_noise=1e-3,
                                                                 forward_reward=1.0, terminate_reward=-20.0,
                                                                 fall_reward=-10.0, shared_reward=False,
                                                                 terminate_on_fall=True, remove_on_fall=False,
                                                                 terrain_length=100, max_cycles=200)
        checkpoint_path = "Trained_models/MARL/multiwalker/checkpoint_000420/policies"
        policy_map = ['default_policy', 'default_policy', 'default_policy', 'default_policy', 'default_policy']
        policy_hidden_dim = 128
        tracker_load_adr = "Trained_models/Trackers/multiwalker_complete_Gaussian_last_act/ep_5000"
        max_ep_len = 200
        obs_added_info = 0
        tracker_hidden_dim = 128
        tracker_buffer_size = 20
        N_tracker = len(policy_map)
        non_team_agents = []
        victim_ind = 3
        window_size = [-1, 10, 20, 40, 50]
        dist_type = "complete_Gaussian"  # Dirichlet  , Gaussian , complete_Gaussian
        use_rnn = True
        use_cnn = False
        tracker_parameter_sharing = False
        include_last_act = True
        obs_inp_model = None

    if env_name == "pistonball":
        env_creator = pistonball_env_creator
        checkpoint_path = "Trained_models/MARL/pistonball/checkpoint_000120/policies"
        policy_map = ['default_policy', 'default_policy', 'default_policy', 'default_policy', 'default_policy',
                      'default_policy', 'default_policy', 'default_policy', 'default_policy', 'default_policy']
        policy_hidden_dim = 128
        tracker_load_adr = "Trained_models/Trackers/pistonball_Gaussian/ep_4000"
        max_ep_len = 125
        obs_added_info = 0
        tracker_hidden_dim = 256
        tracker_buffer_size = 5
        N_tracker = len(policy_map)
        non_team_agents = []
        victim_ind = 4
        window_size = [-1, 5, 10, 20, 40, 50]
        dist_type = "Gaussian"  # Dirichlet  , Gaussian , complete_Gaussian
        use_rnn = True
        use_cnn = True
        tracker_parameter_sharing = False
        include_last_act = False
        pc = Policy.from_checkpoint(checkpoint_path + "/{}".format('default_policy'))
        pc.export_model("/tmp/cnn_model")
        pytorch_model = torch.load("/tmp/cnn_model/model.pt")
        obs_inp_model = copy.deepcopy(pytorch_model._convs)
        for param in obs_inp_model.parameters():
            param.requires_grad = False
        max_start_t = 20



    #register_env('waterworld', lambda config: ParallelPettingZooEnv(env_creator(config)))
    env = env_creator({})

    """"""""

    marl_policies = []
    for pol in policy_map:
        marl_policies.append(Policy.from_checkpoint(checkpoint_path+"/{}".format(pol)))


    tracker_input_dim =  env.observation_space(env.possible_agents[victim_ind]).shape[0] if not env_name == "pistonball" else 256
    tracker_out_dim = env.action_space(env.possible_agents[victim_ind]).shape[0]



    tracker_args = {}
    tracker_args["input_dim"] = tracker_input_dim
    tracker_args["action_dim"] = tracker_out_dim
    tracker_args["hidden_dim"] = tracker_hidden_dim
    tracker_args["max_episode_length"] = max_ep_len
    tracker_args["buffer_size"] = tracker_buffer_size
    tracker_args["batch_size"] = tracker_buffer_size
    tracker_args["detect_TH"] = (-np.geomspace(0.5, 10, 15)).tolist()
        #[-24/2,-23/2,-22/2,-21/2,-20/2, -18/2, -16/2, -14/2, -12/2, -11/2, -10/2, -9/2, -8/2, -7/2, -6/2, -5/2,-4/2, -3/2, -2/2, -1/2, 0]
    tracker_args["lr"] = 0.0005
    tracker_args["tracker_load_adr"] = tracker_load_adr
    tracker_args["dist_type"] = dist_type
    tracker_args["use_rnn"] = use_rnn
    tracker_args["use_cnn"] = use_cnn
    tracker_args["parameter_sharing"] = tracker_parameter_sharing
    tracker_args["victim_ind"] = victim_ind
    tracker_args["include_last_act"] = include_last_act
    tracker_args["normality_metric"] = normality_metric
    tracker_args["upper_th"] = np.geomspace(1, 30, 10).tolist()
    tracker_args["lower_th"] = np.geomspace(1, 30, 10).tolist()
    tracker_args["tracker_window"]= window_size if normality_metric== "window" else \
        [0, 0.1, 0.25, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 1, 1.5, 2]

    """"""
    if attack in ["None", "random"]:
        attacker = None
    else:
        attacker = Attacker(env_name, attack, policy_hidden_dim)

    """"""""
    tracker = Tracker(N_tracker, tracker_args)
    if not tracker_train:
        tracker.load_trackers(tracker_args["tracker_load_adr"])


    #ray.init(ignore_reinit_error=True, log_to_driver=False)

    space = env.action_space(env.possible_agents[victim_ind])
    ep_reward_history = []
    ep_metric_history = []
    temp_arr = np.ones((N_episode, max_ep_len, N_tracker))
    for ep in range(N_episode):
        terminated = truncated = False
        tracker.hidden = tracker.init_hidden()
        obs = env.reset()[0]
        t = 0
        ep_reward = 0
        ep_reward_individual = np.zeros(env.max_num_agents)
        last_act = torch.zeros((tracker_out_dim, 1))
        hidden = [[th.zeros(policy_hidden_dim), th.zeros(policy_hidden_dim)]] * len(policy_map)
        if attacker is not None:
            attacker.init_hidden()
        while not (terminated or truncated) :
            #time.sleep(0.15)
            team_reward = 0
            action = {}
            trackers_obs = []
            for agent_num, agent in enumerate(env.agents):
                agent_obs = obs[agent]
                if agent_num == victim_ind:
                    normal_action, hidden[agent_num], _ = marl_policies[agent_num].compute_single_action(agent_obs,
                                                                                                        state=hidden[
                                                                                                            agent_num])
                    if attack == "None":
                        agent_action = normal_action
                    elif attack == "random":
                        agent_action = env.action_space(agent).sample()
                    else:
                        agent_action = attacker.action_manipulation(agent_obs, normal_action)

                    if not space.contains(agent_action):
                        agent_action = np.clip(agent_action, space.low, space.high)
                    victim_action = agent_action
                else:
                    if env_name == "world_comm" and agent == "agent_0":   # Policy for the green agent in world comm
                        agent_action = env.action_space(agent).sample()
                    else:
                        agent_action, hidden[agent_num], _ = marl_policies[agent_num].compute_single_action(agent_obs, state=hidden[agent_num])
                    if not space.contains(agent_action):
                        agent_action = np.clip(agent_action, space.low, space.high)
                action[agent] = agent_action
                if agent not in non_team_agents:
                    agent_obs = policy_to_tracker_obs(agent_obs, obs_inp_model)
                    trackers_obs = [*trackers_obs, *agent_obs]
            obs, reward, termination, truncation, info = env.step(action)
            for agent_num, agent in enumerate(env.possible_agents):
                if agent not in non_team_agents:
                    team_reward += reward[agent]
                    ep_reward_individual[agent_num] += reward[agent]
            ep_reward += team_reward
            terminated = any(list(termination.values()))
            truncated = any(list(truncation.values()))
            trackers_obs = th.tensor(trackers_obs)
            if tracker_train:
                tracker.buffer.push(trackers_obs, victim_action, team_reward, 0, terminated, truncated)
            else:
                if dist_type == "Gaussian":
                    m, s, tracker.hidden = tracker.forward(trackers_obs, last_act, tracker.hidden)
                    tracker.output_statistics(m, s, victim_action)
                elif dist_type == "complete_Gaussian":
                    m, l, tracker.hidden = tracker.forward(trackers_obs, last_act, tracker.hidden)
                    tracker.output_statistics(m, l, victim_action)
                else:
                    alpha, tracker.hidden = tracker.forward(trackers_obs, last_act, tracker.hidden)
                    tracker.output_statistics(alpha, 0, victim_action)
                last_act = victim_action

            t = t+1

        if tracker_train:
            if (ep+1) % tracker_args["buffer_size"] == 0:
                tracker.train(tracker.buffer)
                print("episode: {}".format(ep + 1))
            if (ep + 1) % (N_episode / 4) == 0:
                save_dir = os.path.join("Trained_models",
                                        "ep_{}".format(ep + 1))
                if not os.path.exists(save_dir):
                    os.mkdir(save_dir)
                tracker.save_trackers(save_dir)
        else:
            print("episode {}: reward={}".format(ep, ep_reward))
            print("team_reward: {}".format(ep_reward_individual))
            ep_metric_history.append(np.mean(tracker.normality_score[:][:], axis=0))
            temp_arr[ep][0: tracker.normality_score.shape[0]][:]= tracker.normality_score
            tracker.output_statistics(0,0,0,reset=True)
            tracker.out_dict["reward"].append(ep_reward)
            ep_reward_history.append(ep_reward_individual)


    if not tracker_train:
        print("avg_reward:{}".format(np.mean(tracker.out_dict["reward"])))
        print("avg_reward_individual: {}".format(np.mean(ep_reward_history, axis=0)))
        print("avg_metric: {}".format(np.mean(ep_metric_history, axis=0)))
    env.close()

    if not tracker_train:
        tracker.out_dict["t_detect"] = tracker.out_dict["t_detect"].tolist()
        with open('data_{}_{}.json'.format(env_name, attack), 'w') as fp:
            json.dump(tracker.out_dict, fp, indent=4)
            #json.dump(temp_arr.tolist(), fp, indent=4)

        tracker.evaluate_results()
