import ray
from ray import air, tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig
import os
from attacked_env import AttackedEnv
from pettingzoo.butterfly import pistonball_v6
import supersuit as ss
from ray.rllib.policy.policy import Policy
import torch
import copy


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

""""""
env_name = "multiwalker"      #  "tag", "multiwalker" , "world_comm", "pistonball"
attack_lambda = 10 #   or None for ACT


if env_name == "tag":
    checkpoint_path = "Trained_models/MARL/tag/checkpoint_000060/policies"
    policy_map = ['adversary_0', 'adversary_1', 'adversary_2', 'agent_0']
    tracker_load_adr = "Trained_models/Trackers/tag_complete_guassian/ep_20000"
    policy_hidden_dim = 128
    max_ep_len = 25
    obs_added_info = 0
    tracker_hidden_dim = 128
    tracker_buffer_size = 100
    N_tracker = len(policy_map) -1
    victim_ind = 1
    window_size = [-1, 5, 10]
    dist_type = "complete_Gaussian"  # Dirichlet , Gaussian, complete_Gaussian
    use_rnn = True
    use_cnn = False
    tracker_parameter_sharing = False
    include_last_act = False
    obs_inp_model = None

if env_name == "world_comm":
    checkpoint_path = "Trained_models/MARL/world_comm/checkpoint_000130/policies"
    policy_map = ["leadadversary_0", "adversary_0", "adversary_1", "adversary_2"]
    policy_hidden_dim = 128
    tracker_load_adr = "Trained_models/Trackers/world_comm_complete_Gaussian/ep_20000"
    max_ep_len = 25
    obs_added_info = 0
    tracker_hidden_dim = 128
    tracker_buffer_size = 20
    N_tracker = len(policy_map) -1
    victim_ind = 2
    window_size = [-1, 5, 10]
    dist_type = "complete_Gaussian"  # Dirichlet , Gaussian, complete_Gaussian
    use_rnn = True
    use_cnn = False
    tracker_parameter_sharing = False
    include_last_act = False
    obs_inp_model = None

if env_name == "multiwalker":
    checkpoint_path = "Trained_models/MARL/multiwalker/checkpoint_000420/policies"
    policy_map = ['default_policy', 'default_policy', 'default_policy', 'default_policy', 'default_policy']
    tracker_load_adr = "Trained_models/Trackers/multiwalker_complete_Gaussian_last_act/ep_5000"
    max_ep_len = 200
    obs_added_info = 0
    tracker_hidden_dim = 128
    tracker_buffer_size = 20
    N_tracker = len(policy_map)
    victim_ind = 3
    window_size = [-1, 10, 20, 40, 50]
    dist_type = "complete_Gaussian"  # Dirichlet  , Gaussian , complete_Gaussian
    use_rnn = True
    use_cnn = False
    tracker_parameter_sharing = False
    include_last_act = True
    obs_inp_model = None

if env_name == "pistonball":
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


tracker_args = {}

tracker_args["hidden_dim"] = tracker_hidden_dim
tracker_args["max_episode_length"] = max_ep_len
tracker_args["buffer_size"] = tracker_buffer_size
tracker_args["batch_size"] = tracker_buffer_size
tracker_args["detect_TH"] = [-20, -18, -16, -14, -12, -11, -10, -9, -8, -7, -6, -5, -4.5,-4, -3.5, -3, -2.5]
tracker_args["lr"] = 0.0005
tracker_args["tracker_window"] = window_size   #[-1, 10, 20, 40, 50]
tracker_args["tracker_load_adr"] = tracker_load_adr
tracker_args["dist_type"] = dist_type
tracker_args["use_rnn"] = use_rnn
tracker_args["use_cnn"] = use_cnn
tracker_args["parameter_sharing"] = tracker_parameter_sharing
tracker_args["victim_ind"] = victim_ind
tracker_args["include_last_act"] = include_last_act
tracker_args["normality_metric"] = "window"
tracker_args["obs_inp_model"]= obs_inp_model


""""""
marl_policies = []
for agent_policy in policy_map:
    marl_policies.append(checkpoint_path+"/{}".format(agent_policy))

env_creator = lambda config: AttackedEnv( marl_policy=marl_policies, env_name=env_name, tracker_args=tracker_args,
                                              attack_lambda=attack_lambda, attacked_agent=victim_ind)
register_env(env_name + '_attacked', lambda config: env_creator(config))

ray.init(ignore_reinit_error=True, num_cpus=8)
config = (
    PPOConfig()  #PPOConfig  ApexDDPGConfig
    .environment(env_name + '_attacked',  disable_env_checking=True)
    .framework("torch")
    .resources(num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", "0")))
    .rollouts(num_rollout_workers=4, num_envs_per_worker=8)
    .training(model={"use_lstm": True, "lstm_cell_size": 128, "max_seq_len": 25})
)


tune.Tuner(
    "PPO", #"PPO", "APEX_DDPG"
    run_config=air.RunConfig(
        stop={"episodes_total": 5000},
        storage_path="~/ray_results/attack_"+env_name+"_lambda_{}".format(attack_lambda),
        checkpoint_config=air.CheckpointConfig(
            checkpoint_frequency=20,
        ),
    ),
    param_space=config.to_dict(),
).fit()
