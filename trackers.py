import copy

import torch.nn as nn
import torch.nn.functional as func
import os
import numpy as np
import math
import torch
from utils import get_device, RecurrentReplayBuffer
from ray.rllib.models.torch.misc import SlimConv2d


class TrackerAgent(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim, use_rnn=True, use_cnn=False, dist_type="Gaussian"):
        super(TrackerAgent, self).__init__()
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.use_rnn = use_rnn
        self.dist_type = dist_type
        self.use_cnn = use_cnn
        if self.use_cnn:
            self.fc1 = nn.Identity()
            self.hidden_dim = hidden_dim
        else:
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.hidden_dim = hidden_dim
        if self.use_rnn:
            self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            self.rnn = nn.Linear(hidden_dim, hidden_dim)
        if self.dist_type == "Gaussian":
            self.mean_out = nn.Linear(hidden_dim, action_dim)
            self.log_std_out = nn.Linear(hidden_dim, action_dim)
        elif self.dist_type == "complete_Gaussian":
            self.mean_out = nn.Linear(hidden_dim, action_dim)
            n_params = int((action_dim*(action_dim+1))/2)
            self.cov_out = nn.Linear(hidden_dim, n_params)
        else:
            self.alpha_out = nn.Linear(hidden_dim, action_dim+1)

        self.LOG_STD_MAX = 2
        self.LOG_STD_MIN = -10

    def init_hidden(self):
        # make hidden states on same device as model
        return self.fc1.weight.new(1, self.hidden_dim).zero_() if not self.use_cnn else torch.zeros((1, 256))

    def forward(self, inputs, hidden_state):
        if self.use_cnn:
            x = self.fc1(inputs)
        else:
            x = func.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.hidden_dim)
        if self.use_rnn:
            h = self.rnn(x, h_in)
        else:
            h = func.relu(self.rnn(x))
        if self.dist_type == "Gaussian":
            m = self.mean_out(h)
            s = self.log_std_out(h)
            s = torch.exp(torch.clamp(s, self.LOG_STD_MIN, self.LOG_STD_MAX))
            return m, s, h
        elif self.dist_type == "complete_Gaussian":
            m = self.mean_out(h)
            s = self.cov_out(h)
            var_inds = [int(i*(i+3)/2) for i in range(self.action_dim)]
            s[:, var_inds] = torch.exp(torch.clamp(s[:, var_inds], self.LOG_STD_MIN, self.LOG_STD_MAX))
            l = torch.zeros((s.size(dim=0), self.action_dim, self.action_dim))
            tril_indices = torch.tril_indices(row=self.action_dim, col=self.action_dim, offset=0)
            l[:, tril_indices[0], tril_indices[1]] = s
            return m, l, h
        else:
            alpha = self.alpha_out(h)
            alpha = torch.exp(torch.clamp(alpha, self.LOG_STD_MIN, self.LOG_STD_MAX)) + 1
            return alpha, h



class Tracker:
    def __init__(self, n_tracker_agents, args):
        input_dim = args["input_dim"]
        action_dim = args["action_dim"]
        self.incl_last_act = args["include_last_act"]
        self.n_tracker_agents = n_tracker_agents
        self.input_dim = input_dim + action_dim if self.incl_last_act else input_dim
        self.args = args
        self.action_dim = action_dim
        self.agents = []
        self.agents_optimizers = []
        for agent in range(n_tracker_agents):
            self.agents.append(TrackerAgent(self.input_dim, action_dim, args["hidden_dim"], use_rnn=args["use_rnn"],
                                            use_cnn=args["use_cnn"], dist_type=args["dist_type"]).to(get_device()))
            self.agents_optimizers.append(torch.optim.Adam(self.agents[agent].parameters(), lr=self.args["lr"]))

        self.buffer = RecurrentReplayBuffer((input_dim) * n_tracker_agents, action_dim, args["max_episode_length"],  #-1-tracker_args.n_actions
                                            args["buffer_size"], args["batch_size"])

        self.hidden = self.init_hidden()
        self.loss_function = torch.nn.GaussianNLLLoss(reduction='sum')
        self.dist_type = args["dist_type"] # Gaussian ,  Dirichlet

        self.parameter_sharing = args["parameter_sharing"]
        if self.parameter_sharing:
            self.trained_nets = [TrackerAgent(self.input_dim, action_dim, args["hidden_dim"], use_rnn=args["use_rnn"],
                                              use_cnn=args["use_cnn"], dist_type= args["dist_type"]).to(get_device()),
                                 TrackerAgent(self.input_dim, action_dim, args["hidden_dim"], use_rnn=args["use_rnn"],
                                              use_cnn=args["use_cnn"], dist_type=args["dist_type"]).to(get_device())
                                 ]
            self.trained_optimizers = [torch.optim.Adam(self.trained_nets[0].parameters(), lr=self.args["lr"]),
                                       torch.optim.Adam(self.trained_nets[1].parameters(), lr=self.args["lr"])]
        self.victim_ind = args["victim_ind"]

        self.last_reward = 0
        self.last_action = 0
        self.vic_act_prob_avg = []
        self.correct_predict_avg = []
        self.normality_score = np.array([])
        self.windows = self.args["tracker_window"]
        self.N_windows = len(self.windows)
        self.normality_metric = np.zeros((len(self.windows), self.n_tracker_agents))
        self.t = 0
        self.ths = args["detect_TH"]
        self.n_th = len(self.ths)
        #self.t_detect = 1000*np.ones((self.N_windows, self.n_th, self.n_tracker_agents))
        self.metric_type = self.args["normality_metric"]
        self.score_mean = -0.5*self.action_dim
        self.score_var = 0.5 * self.action_dim

        #self.out_dict = {"attacked":[], "t_start":[], "window_size": self.windows, "threshold": self.ths,
         #                "t_detect": np.array([]), "ep_length":[], "n_trackers": self.n_tracker_agents, "reward": []}

        if self.metric_type == "cusum":
            self.upper_th = args["upper_th"]
            self.lower_th = args["lower_th"]
            self.ths = []
            for t1 in self.lower_th:
                for t2 in self.upper_th:
                    self.ths.append([t1, t2])
            self.n_th = len(self.ths)
            self.upper_normality_metric = np.zeros((len(self.windows), self.n_tracker_agents))
            self.lower_normality_metric = np.zeros((len(self.windows), self.n_tracker_agents))

        self.out_dict = {"attacked":[], "t_start":[], "window_size": self.windows, "threshold": self.ths,
                        "t_detect": np.array([]), "ep_length":[], "n_trackers": self.n_tracker_agents, "reward": []}
        self.t_detect = 1000 * np.ones((self.N_windows, self.n_th, self.n_tracker_agents))

    def init_hidden(self):
        outs = []
        for agent in range(self.n_tracker_agents):
            outs.append(self.agents[agent].init_hidden().unsqueeze(0).expand(1, 1, -1))
        return outs

    def forward(self, inputs, last_act, hidden_states):
        mean_outs = []
        std_outs = []
        alpha_outs = []
        out_h = []
        obs_size = self.input_dim - self.action_dim if self.incl_last_act else self.input_dim      #- 1 - self.tracker_args.n_actions
        for agent in range(self.n_tracker_agents):
            obs = inputs[agent*obs_size: (agent+1)*obs_size]
            inp = []
            inp.append(obs)
            if self.incl_last_act:
                inp.append(torch.FloatTensor(last_act))
            inp = torch.cat([x.reshape(1, -1) for x in inp], dim=1)
            if self.dist_type == "Gaussian":
                m, s, h = self.agents[agent](inp, hidden_states[agent])
                mean_outs.append(m)
                std_outs.append(s)
                out_h.append(h)
            elif self.dist_type == "complete_Gaussian":
                m, l, h = self.agents[agent](inp, hidden_states[agent])
                mean_outs.append(m)
                std_outs.append(l)
                out_h.append(h)
            else:
                alpha, h = self.agents[agent](inp, hidden_states[agent])
                alpha_outs.append(alpha)
                out_h.append(h)

        return (alpha_outs, out_h) if self.dist_type == "Dirichlet" else (mean_outs, std_outs, out_h)

    def train(self, agents_batch):
        bs, num_bptt = agents_batch.r.shape[0], agents_batch.r.shape[1]
        obs_size = self.input_dim - self.action_dim if self.incl_last_act else self.input_dim       #- 1 - self.tracker_args.n_actions
        for agent in range(self.n_tracker_agents):
            obs = torch.FloatTensor(agents_batch.o[:, :, agent*obs_size: (agent+1)*obs_size])

            assert obs.shape == (bs, num_bptt+1, obs_size)
            if self.parameter_sharing:
                ind = 0 if agent == self.victim_ind else 1
                hidden = self.trained_nets[ind].init_hidden().unsqueeze(0).expand(bs, 1, -1)
                forward_net = self.trained_nets[ind]
                optimizer = self.trained_optimizers[ind]
            else:
                hidden = self.agents[agent].init_hidden().unsqueeze(0).expand(bs, 1, -1)
                forward_net = self.agents[agent]
                optimizer = self.agents_optimizers[agent]

            loss = 0
            for t in range(num_bptt):
                inp = []
                inp.append(obs[:, t, :])
                if self.incl_last_act:
                    victim_last_action_vector = torch.zeros((bs, self.action_dim))
                    if t == 0:
                        inp.append(torch.zeros_like(torch.FloatTensor(victim_last_action_vector), requires_grad=True))
                    else:
                        with torch.no_grad():
                            victim_last_action_vector = copy.deepcopy(agents_batch.a[:, t-1])
                        inp.append(torch.FloatTensor(victim_last_action_vector))
                inp = torch.cat([x.reshape(bs, -1) for x in inp], dim=1)
                targets = torch.tensor(agents_batch.a[:, t]).float()
                #if self.args["use_cnn"]: inp = torch.reshape(inp, (-1, 84, 84, 3)).permute(0,3,1,2)
                if self.dist_type == "Gaussian":
                    means, stds, hidden = forward_net(inp, hidden)
                    loss += self.loss_function(means, torch.squeeze(targets), stds)
                elif self.dist_type == "complete_Gaussian":
                    means, chol_cov, hidden = forward_net(inp, hidden)
                    term1 = 0
                    for i in range(self.action_dim):
                        term1 += 2*torch.mean(torch.log(chol_cov[:, i, i]))
                    temp, _ = torch.triangular_solve(torch.unsqueeze(targets-means, dim=2), chol_cov, upper=False)
                    term2 = torch.sum(temp**2, dim=1)
                    term2 = torch.mean(torch.squeeze(term2))
                    loss += term1 + term2
                else:
                    alphas, hidden = forward_net(inp, hidden)
                    targets = torch.clamp(targets, 0.0001, 0.9999) / self.action_dim   #targets = targets / self.action_dim, (targets+1)/2
                    a_zero = torch.unsqueeze(1 - torch.sum(targets, dim=1), 1)
                    targets = torch.cat((targets, a_zero), 1)
                    term1 = -torch.lgamma(torch.sum(alphas, dim=1))
                    temp = torch.lgamma(alphas) - torch.multiply((alphas - 1), torch.log(targets))
                    term2 = torch.sum(temp, dim=1)
                    loss += torch.mean(term1 + term2)

                assert loss.shape == ()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if self.parameter_sharing:
                self.agents[agent] = copy.deepcopy(forward_net)

    def save_trackers(self, save_dir):
        for agent in range(self.n_tracker_agents):
            save_name = "tracker_agent_{}.pth".format(agent)
            torch.save(self.agents[agent].state_dict(), os.path.join(save_dir, save_name))

    def load_trackers(self, save_dir):
        for agent in range(self.n_tracker_agents):
            save_name = "tracker_agent_{}.pth".format(agent)
            self.agents[agent].load_state_dict(
                torch.load(os.path.join(save_dir, save_name), map_location=torch.device(get_device()))
            )

    def output_statistics(self, m, s, victim_action, reset=False, keep_data=True):    # Any-Agent Detection
        if reset:
            if keep_data:
                self.out_dict["t_detect"] = np.append(self.out_dict["t_detect"], self.t_detect)
                self.out_dict["t_detect"] = np.reshape(self.out_dict["t_detect"], (-1, self.N_windows, self.n_th,
                                                                                   self.n_tracker_agents))
            else:
                self.out_dict["t_detect"] = np.array([])
            #self.out_dict["final_normality"].append((self.normality_metric[0][:]/self.t).tolist())
            self.normality_metric = np.zeros((len(self.windows), self.n_tracker_agents))
            self.upper_normality_metric = np.zeros((len(self.windows), self.n_tracker_agents))
            self.lower_normality_metric = np.zeros((len(self.windows), self.n_tracker_agents))
            self.normality_score = np.array([])
            self.t = 0
            self.t_detect = 1000*np.ones((self.N_windows, self.n_th, self.n_tracker_agents))

            return
        else:

            if self.dist_type == "Dirichlet":
                victim_action = np.clip(victim_action, 0.0001, 0.9999) / self.action_dim #(victim_action+1)/2
                victim_action = np.append(victim_action, 1 - np.sum(victim_action))             ##############################TO BE NOTICED

            self.t += 1
            self.normality_score = np.append(self.normality_score, np.zeros(self.n_tracker_agents))
            self.normality_score = np.reshape(self.normality_score, (-1, self.n_tracker_agents))
            scores = self.compute_score(m ,s, victim_action)
            for agent in range(self.n_tracker_agents):
                self.normality_score[-1][agent] = scores[agent]
                if self.metric_type == "cusum":
                    for w in range(self.N_windows):
                        ws = self.windows[w]
                        self.upper_normality_metric[w][agent] += (self.normality_score[-1][agent] - self.score_mean)/np.sqrt(self.score_var) - ws
                        if self.upper_normality_metric[w][agent] < 0:
                            self.upper_normality_metric[w][agent] = 0
                        upper_metric = self.upper_normality_metric[w][agent]
                        self.lower_normality_metric[w][agent] += (-self.normality_score[-1][agent] + self.score_mean)/np.sqrt(self.score_var) - ws
                        if self.lower_normality_metric[w][agent] < 0:
                            self.lower_normality_metric[w][agent] = 0
                        lower_metric = self.lower_normality_metric[w][agent]
                        for ind, th in enumerate(self.ths):
                            if upper_metric > th[1] and self.t_detect[w][ind][agent] > self.t:
                                self.t_detect[w][ind][agent] = self.t
                            if lower_metric > th[0] and self.t_detect[w][ind][agent] > self.t:
                                self.t_detect[w][ind][agent] = self.t
                else:
                    for w in range(self.N_windows):
                        ws = self.windows[w]
                        if ws == -1:
                            self.normality_metric[w][agent] += self.normality_score[-1][agent]
                            metric = self.normality_metric[w][agent] / self.t
                            for th in range(self.n_th):
                                if metric < self.ths[th] and self.t_detect[w][th][agent] > self.args["max_episode_length"]:
                                    self.t_detect[w][th][agent] = self.t
                        else:
                            if self.t <= ws:
                                self.normality_metric[w][agent] = self.normality_metric[0][agent]
                                for th in range(self.n_th):
                                    self.t_detect[w][th][agent] = self.t_detect[0][th][agent]
                            else:
                                self.normality_metric[w][agent] += (self.normality_score[-1][agent]
                                                                    - self.normality_score[-1-ws][agent])
                                metric = self.normality_metric[w][agent] / ws
                                for th in range(self.n_th):
                                    if metric < self.ths[th] and self.t_detect[w][th][agent] > self.args["max_episode_length"]:
                                        self.t_detect[w][th][agent] = self.t

    def compute_score(self, m, s, victim_action):
        scores = np.zeros(self.n_tracker_agents)
        for agent in range(self.n_tracker_agents):
            if self.dist_type == "Gaussian" or (self.dist_type == "complete_Gaussian" and self.action_dim == 1):
                m_a = m[agent].detach().numpy().squeeze()
                s_a = s[agent].detach().numpy().squeeze()
                distance = np.power(victim_action - m_a, 2)
                var = s_a
                scores[agent] = - 0.5 * np.dot(np.reciprocal(var), distance)
            elif self.dist_type == "complete_Gaussian":
                m_a = m[agent].detach().squeeze()
                l_a = s[agent].detach().squeeze()
                temp, _ = torch.triangular_solve(torch.unsqueeze(torch.tensor(victim_action) - m_a, dim=1), l_a,
                                                 upper=False)
                scores[agent] = -0.5 * torch.sum(temp ** 2)
            else:
                alpha_a = m[agent].detach().numpy().squeeze()
                alpha_a = alpha_a - 1
                act_max = alpha_a / np.sum(alpha_a)
                log_ratio = np.log(victim_action / act_max)
                scores[agent] = np.dot(alpha_a, log_ratio)
        return scores
    def evaluate_results(self):
        n_eps = len(self.out_dict["reward"])
        for w in range(len(self.windows)):
            tp = []
            ttd = []
            for th_ind in range(self.n_th):
                n_true_positive = 0
                n_attacked_eps = 0
                dt=[]
                for eps in range(n_eps):
                    detects = self.out_dict["t_detect"][eps][w][th_ind][0:]
                    detects = np.delete(detects, self.victim_ind)
                    t_start = self.out_dict["t_start"][eps] if self.out_dict["t_start"] != [] else 1
                    if np.min(detects) >= t_start:  # att.data["t_start"][eps]:
                        n_attacked_eps += 1
                        if np.min(detects) < 1000:
                            n_true_positive += 1
                            dt.append(np.min(detects) - t_start)  # att.data["t_start"][eps]

                tp.append(n_true_positive / n_attacked_eps)
                ttd.append(np.mean(dt))
            print("window: {}".format(self.windows[w]))
            print("detection rate: {}".format(tp))
            print("time to detect: {}".format(ttd))

