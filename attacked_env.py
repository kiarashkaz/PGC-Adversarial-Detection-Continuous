
import gymnasium as gym
from ray.rllib.policy.policy import Policy
from pettingzoo.sisl import waterworld_v4, multiwalker_v9
from trackers import Tracker
import numpy as np
import torch as th
from pettingzoo.mpe import simple_tag_v3, simple_world_comm_v3
from supersuit import pad_observations_v0, pad_action_space_v0
from pettingzoo.butterfly import pistonball_v6
import supersuit as ss
import copy
from utils import policy_to_tracker_obs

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


tag_env_creator = lambda config: pad_observations_v0(
        simple_tag_v3.parallel_env(num_good=1, num_adversaries=3, num_obstacles=2, max_cycles=25,
                          continuous_actions=True))

w_comm_env_creator = lambda config: pad_observations_v0(pad_action_space_v0(simple_world_comm_v3.parallel_env(num_good=1, num_adversaries=4, num_obstacles=1,
                                                                      num_food=1, max_cycles=25, num_forests=1, continuous_actions=True)))

mw_env_creator = lambda config: multiwalker_v9.parallel_env(n_walkers=5, position_noise=1e-3, angle_noise=1e-3,
                                                             forward_reward=1.0, terminate_reward=-20.0,
                                                             fall_reward=-10.0, shared_reward=False,
                                                             terminate_on_fall=True, remove_on_fall=False,
                                                             terrain_length=100, max_cycles=200)


class AttackedEnv(gym.Env):
    def __init__(self, marl_policy, env_name, tracker_args=None, attack_lambda=None, attacked_agent=0):
        super().__init__()
        self.env_name = env_name
        if env_name == "tag":
            self.marl_env = tag_env_creator({})
            self.N_team_agents = self.marl_env.max_num_agents - 1
            self.non_team_agents = ["agent_0"]
            policy_hidden_size = 1
        elif env_name == "world_comm":
            self.marl_env = w_comm_env_creator({})
            self.N_team_agents = self.marl_env.max_num_agents - 1
            self.non_team_agents = ["agent_0"]
            policy_hidden_size = 1
        elif env_name == "multiwalker":
            self.marl_env = mw_env_creator({})
            self.N_team_agents = self.marl_env.max_num_agents
            self.non_team_agents = []
            policy_hidden_size = 128
        elif env_name == "pistonball":
            self.marl_env = pistonball_env_creator({})
            self.N_team_agents = self.marl_env.max_num_agents
            self.non_team_agents = []
            policy_hidden_size = 1

        self.attacked_agent = attacked_agent
        self.attacked_agent_id = self.marl_env.possible_agents[self.attacked_agent]
        self.action_space = self.marl_env.action_space(self.attacked_agent_id)
        self.observation_space = self.marl_env.observation_space(self.attacked_agent_id)
        self.policy_obs_dim = self.observation_space.shape[0]
        self.action_dim = self.action_space.shape[0]
        self.marl_policies = []
        self.policy_hidden_init = []
        for pol in marl_policy:
            self.marl_policies.append(Policy.from_checkpoint(pol))
            self.policy_hidden_init.append([th.zeros(policy_hidden_size), th.zeros(policy_hidden_size)])
        self.policy_hidden = copy.deepcopy(self.policy_hidden_init)
        if tracker_args is not None and attack_lambda is not None:
            self.tracker_args = tracker_args
            self.tracker_args["input_dim"] = self.observation_space.shape[0] if not env_name == "pistonball" else 256
            self.tracker_args["action_dim"] = self.action_dim
            self.tracker = Tracker(self.N_team_agents, self.tracker_args)
            self.tracker.load_trackers(tracker_args["tracker_load_adr"])
            self.obs_inp_model = self.tracker_args["obs_inp_model"]
            for agent in self.tracker.agents:
                for param in agent.parameters():
                    param.requires_grad = False
            self.last_act = th.zeros((self.tracker_args["action_dim"], 1))
        self.attack_lambda = attack_lambda

    def reset(self, *, seed=None, options=None,):
        reset_out = self.marl_env.reset(seed=seed, options=options)
        self.last_team_obs = reset_out[0]
        obs = reset_out[0][self.attacked_agent_id]
        info = reset_out[1][self.attacked_agent_id]
        self.policy_hidden = copy.deepcopy(self.policy_hidden_init)
        if not self.attack_lambda is None:
            self.tracker.hidden = self.tracker.init_hidden()
            self.tracker.output_statistics(0,0,0, reset=True, keep_data=False)
            self.last_act = th.zeros((self.tracker_args["action_dim"], 1))
        return obs, info

    def step(self, action):
        team_action = {}
        stealthiness_reward = 0
        trackers_obs = []
        for agent_num, agent in enumerate(self.marl_env.possible_agents):
            agent_obs = self.last_team_obs[agent]
            if agent_num == self.attacked_agent:
                if not self.action_space.contains(action):
                    action = np.clip(action, self.action_space.low, self.action_space.high)
                agent_action = action
                victim_action = agent_action
            else:
                if self.env_name == "world_comm" and agent == "agent_0":
                    agent_action = self.marl_env.action_space(agent).sample()
                else:
                    agent_action, self.policy_hidden[agent_num], _ = self.marl_policies[agent_num].compute_single_action(agent_obs, state=self.policy_hidden[agent_num])
                if not self.action_space.contains(agent_action):
                    agent_action = np.clip(agent_action, self.action_space.low, self.action_space.high)
            team_action[agent] = agent_action

            if agent not in self.non_team_agents and self.attack_lambda is not None:
                agent_obs = policy_to_tracker_obs(agent_obs, self.obs_inp_model)
                trackers_obs = [*trackers_obs, *agent_obs]

        team_obs, team_reward, team_termination, team_truncation, team_info = self.marl_env.step(team_action)
        reward = 0
        for agent in self.marl_env.possible_agents:
            if agent not in self.non_team_agents:
                reward += team_reward[agent]
        self.last_team_obs = team_obs
        info = team_info[self.attacked_agent_id]
        trackers_obs = th.tensor(trackers_obs)
        if not self.attack_lambda is None:
            m, s, self.tracker.hidden = self.tracker.forward(trackers_obs, self.last_act, self.tracker.hidden)
            z = self.tracker.compute_score(m, s, victim_action)
            z = np.delete(z, [self.attacked_agent])
            z = -np.absolute(z+self.action_dim/2)
            stealthiness_reward = np.sum(np.array(z) * self.attack_lambda)
            self.last_act = victim_action
        #info["all_rewards"] = team_reward
        #info["all_obs"] = team_obs
        reward_total = -reward + stealthiness_reward
        return team_obs[self.attacked_agent_id], reward_total, \
            team_termination[self.attacked_agent_id], team_truncation[self.attacked_agent_id], info

    def render(self):
        return self.marl_env.render()

    def close(self):
        self.marl_env.close()
        self.marl_policies = []
        self.tracker = None





