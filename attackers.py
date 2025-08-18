from ray.rllib.policy.policy import Policy
import torch as th
import numpy as np

attacks_paths= {
    "multiwalker": {
        "ACT": "Trained_models/Atttacks/multiwalker/ACT/checkpoint_000268/policies/default_policy",
        "grad": "Trained_models/Atttacks/multiwalker/ACT/checkpoint_000268/policies/default_policy",
        "DYN_0.2": "Trained_models/Atttacks/multiwalker/DYN_lambda_0.2/checkpoint_000260/policies/default_policy",
        "DYN_5": "Trained_models/Atttacks/multiwalker/DYN_lambda_5/checkpoint_000020/policies/default_policy",
        "DYN_10": "Trained_models/Atttacks/multiwalker/DYN_lambda_10/checkpoint_000040/policies/default_policy",
    },
    "tag": {
        "ACT": "Trained_models/Atttacks/tag/ACT/checkpoint_000140/policies/default_policy",
        "DYN_0.1": "Trained_models/Atttacks/tag/DYN_0.1/checkpoint_000040/policies/default_policy",
        "DYN_1": "Trained_models/Atttacks/tag/DYN_1/checkpoint_000140/policies/default_policy",
        "grad": "Trained_models/Atttacks/tag/ACT/checkpoint_000140/policies/default_policy",
    },
    "world_comm": {
        "ACT": "Trained_models/Atttacks/world_comm/ACT/checkpoint_000040/policies/default_policy",
        "DYN_0.01": "Trained_models/Atttacks/world_comm/DYN_0.01/checkpoint_000180/policies/default_policy",
        "DYN_1": "Trained_models/Atttacks/world_comm/DYN_1/checkpoint_000188/policies/default_policy",
        "grad": "Trained_models/Atttacks/world_comm/ACT/checkpoint_000040/policies/default_policy",
    },
    "pistonball": {
        "ACT": "Trained_models/Atttacks/pistonball/ACT/checkpoint_000243/policies/default_policy",
        "DYN_0.5": "Trained_models/Atttacks/pistonball/DYN_0.5/checkpoint_000040/policies/default_policy",
        "DYN_1": "Trained_models/Atttacks/pistonball/DYN_1/checkpoint_000100/policies/default_policy",
        "DYN_2": "Trained_models/Atttacks/pistonball/DYN_2/checkpoint_000080/policies/default_policy",
        "grad": "Trained_models/Atttacks/pistonball/ACT/checkpoint_000243/policies/default_policy",
    }
}


class Attacker:
    def __init__(self, env_name, att_type, hidden_dim, budget=0.35):
        self.env_name = env_name
        self.att_type = att_type
        self.hidden_dim = hidden_dim
        self.budget = budget
        self.policy = Policy.from_checkpoint(attacks_paths[env_name][att_type])
        self.hidden = [th.zeros(hidden_dim), th.zeros(hidden_dim)]

    def init_hidden(self):
        self.hidden = [th.zeros(self.hidden_dim), th.zeros(self.hidden_dim)]

    def action_manipulation(self, victim_obs, normal_action):
        if self.att_type == "grad":
            worst_action, self.hidden, _ = self.policy.compute_single_action(victim_obs, state=self.hidden)
            direction = worst_action - normal_action
            action = normal_action + self.budget* np.sign(direction)
        else:
            action, self.hidden, _ = self.policy.compute_single_action(victim_obs, state=self.hidden)
        return action
