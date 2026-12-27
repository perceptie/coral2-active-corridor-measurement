"""Permutation-equivariant parameter-shared actor and privileged set critic."""
import math

import torch
from torch import nn

from coral.config import SimConfig
from .env_wrapper import AGENT_DIM, BAY_DIM


class GatedAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.gate = nn.Linear(2*d, d)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2*d), nn.GLU(), nn.Linear(d, d))
        self.out = nn.LayerNorm(d)

    def forward(self, x, context=None):
        context = x if context is None else context
        update = self.attn(x, context, context, need_weights=False)[0]
        x = self.norm(x + torch.sigmoid(self.gate(torch.cat((x, update), -1)))*update)
        return self.out(x + self.ff(x))


class Actor(nn.Module):
    def __init__(self, d=32, heads=4, share_intention=True):
        super().__init__()
        self.share_intention = share_intention
        self.agent = nn.Sequential(nn.Linear(AGENT_DIM, d), GatedAttention(d, heads))
        self.bay = nn.Sequential(nn.Linear(BAY_DIM, d), GatedAttention(d, heads), GatedAttention(d, heads))
        self.agent_to_bay = GatedAttention(d, heads)
        self.bay_to_agent = GatedAttention(d, heads)
        self.query = nn.Sequential(nn.Linear(3*d, d), nn.Tanh())
        self.keys = nn.Linear(d, 3*d)
        self.outcome_key = nn.Linear(2, 3, bias=False)
        self.pair_head = nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, 3))
        cfg = SimConfig()
        self.register_buffer("service_seconds", torch.tensor([cfg.view_time, cfg.clear_time, cfg.grasp_time]))
        self.stay = nn.Linear(d, 1)
        # At initialization, an en-route robot usually finishes its current leg.
        # Keep this probability stable as the number of legal alternatives grows.
        self.mode_bias = nn.Parameter(torch.tensor([-2., 1.8]))
        nn.init.normal_(self.keys.weight, std=.02)
        nn.init.zeros_(self.stay.bias)
        nn.init.zeros_(self.stay.weight)
        # Initialize short feasible legs and the travel time saved by rerouting.
        # All variants share this physical prior and learn all its weights.
        with torch.no_grad():
            self.pair_head[0].weight[:5].zero_()
            self.pair_head[0].bias[:5].zero_()
            self.pair_head[0].weight[0, 0] = 4.
            self.pair_head[0].weight[1, 6] = 1.
            self.pair_head[0].weight[2, 9] = 6.
            self.pair_head[0].weight[3, 8] = 1.5
            self.pair_head[0].weight[4, 4] = -1.
            self.pair_head[0].bias[4] = 1.
            self.pair_head[-1].weight[:, :5] = torch.tensor([-4., 2., 3., 1.2, 1.])
            self.pair_head[-1].bias.copy_(torch.tensor([0., .15, .5]))
            # The simulator's unchanged failed grasp is deterministic. Retain it
            # as a legal option but initialize a lower score for an identical retry.
            self.outcome_key.weight.copy_(torch.tensor([[0., -.4], [0., .15], [-4.8, 0.]]))

    def local_tokens(self, agent, bay, ego):
        """Expose peer reservations or hide travelling peers, retaining the ego's own task."""
        idx = torch.arange(len(ego), device=ego.device)
        center = agent[idx, ego, 7:9].unsqueeze(1)
        agent = agent.clone()
        bay = bay.clone()
        if self.share_intention:
            own = agent[idx, ego]
            distance = (bay[:, :, 15:17]-own[:, None, 13:15]).abs().sum(-1)
            skill = own[:, None, 10:13]
            counts = bay[:, :, 19:22]
            # Physical slots have distinct positions. Splitting an ambiguous
            # tie symmetrically also preserves equivariance for coincident tokens.
            matches = (distance == distance.amin(1, keepdim=True)) & ((counts*skill).sum(-1) > 0)
            share = matches.to(counts.dtype)/matches.sum(1, keepdim=True).clamp_min(1)
            removed = share[:, :, None]*skill
            remaining = (counts-removed).clamp_min(0)
            bay[:, :, 19:22] = remaining
            bay[:, :, 22:25] = torch.where((removed > 0) & (remaining == 0), 1., bay[:, :, 22:25])
        else:
            peer = torch.arange(agent.size(1),device=ego.device)[None] != ego[:,None]
            private = peer & (agent[:, :, 5]>.5)
            agent[:, :, 9:15] = agent[:, :, 9:15].masked_fill(private[:, :, None], 0.)
            bay[:, :, 19:25] = 0.
        assigned = agent[:, :, 10:13].sum(-1, keepdim=True)
        agent[:, :, 13:15] = (agent[:, :, 13:15]-center)*assigned
        agent[:, :, 7:9] = agent[:, :, 7:9]-center
        bay[:, :, 15:17] = bay[:, :, 15:17]-center
        bay[:, :, 17] = bay[:, :, 15:17].abs().sum(-1)
        return agent, bay

    def pair_features(self, agents, bay, ego):
        own = agents[torch.arange(len(ego), device=ego.device), ego]
        speed = own[:, None, 3].clamp_min(1e-6)
        travel = bay[:, :, 17] * own[:, None, 16] / speed
        inv_horizon = own[:, None, 17].clamp_min(1e-8)
        seconds = travel / inv_horizon
        service = self.service_seconds[None, None, :] * inv_horizon[:, :, None]
        feasible = (travel[:, :, None] + service <= bay[:, :, 25:26]).to(bay.dtype)
        demand = bay[:, :, 12:15]
        # The normalised target-pixel fraction in raw variants is not a certificate.
        corridor_visible = demand.any(-1).to(bay.dtype)
        cue = torch.stack((bay[:, :, 27], bay[:, :, 5], bay[:, :, 0]*corridor_visible), -1)
        upstream = ((bay[:, :, 19:22] > 0) & (bay[:, :, 22:25] <= travel[:, :, None]))
        # Scout and clearer already ahead may enable the next stage of the chain.
        pipeline = torch.stack((upstream[:, :, 1], upstream[:, :, 0],
                                upstream[:, :, :2].any(-1)), -1).to(bay.dtype)
        if self.share_intention:
            # Compare arrival times including peers' advertised outstanding legs.
            # An idle or travelling robot's current position is public. For a busy
            # peer, the conservative forecast starts after its known commitment.
            busy = agents[:, :, 10:13].sum(-1) > 0
            origin = torch.where(busy[:, :, None], agents[:, :, 13:15], agents[:, :, 7:9])
            leg = (origin[:, :, None]-bay[:, None, :, 15:17]).abs().sum(-1)
            remaining_service = (agents[:, :, 10:13] * self.service_seconds).sum(-1)
            release = agents[:, :, 9] + agents[:, :, 5]*remaining_service*own[:, None, 17]
            peer_eta = release[:, :, None] + leg * own[:, None, None, 16] / agents[:, :, 3:4].clamp_min(1e-6)
            peer = torch.arange(agents.size(1),device=ego.device)[None] != ego[:, None]
            capable = (agents[:, :, :3] > .5) & peer[:, :, None]
            # Overlapping known service intervals at a single physical bay
            # produce a stale arrival. A preceding service that finishes first
            # remains a useful pipeline signal.
            same_bay = (origin[:, :, None]-bay[:, None, :, 15:17]).abs().sum(-1) < 1e-6
            reserving = same_bay & (busy & peer)[:, :, None]
            peer_start = agents[:, :, 5]*agents[:, :, 9]
            overlap = ((peer_start[:, :, None, None] < (travel[:, :, None]+service)[:, None])
                       & (release[:, :, None, None] > travel[:, None, :, None])
                       & reserving[:, :, :, None]).any(1)
            pipeline = torch.where(overlap, -torch.ones_like(pipeline), pipeline)
            nearest = peer_eta[:, :, :, None].masked_fill(~capable[:, :, None], torch.inf).amin(1)
            margin = ((nearest - travel[:, :, None]) / (.05 + travel[:, :, None])).clamp(-1.,1.)
            pipeline = pipeline + torch.where(torch.isfinite(nearest), margin, torch.zeros_like(margin))
        excess = (own[:, None, :3].sum(-1)-1.)/2.
        saved = own[:, None, 5] * (own[:, None, 9] - travel)
        fields = (travel, 1./(1.+seconds), demand, excess.expand_as(travel),
                  bay[:, :, 9], bay[:, :, 25], feasible, cue, pipeline, saved)
        return torch.stack([v if v.ndim == 3 else v[:, :, None].expand_as(demand) for v in fields], -1)

    def forward(self, agent, bay, ego, mask):
        # One row per acting robot. Tokens have no ID or order embedding.
        idx = torch.arange(len(ego), device=ego.device)
        agent, bay = self.local_tokens(agent,bay,ego)
        a, b = self.agent(agent), self.bay(bay)
        x, y = self.agent_to_bay(a, b), self.bay_to_agent(b, a)
        q = self.query(torch.cat((x[idx, ego], x.mean(1), y.mean(1)), -1))
        keys = self.keys(y).reshape(len(ego), y.shape[1], 3, -1)
        # The final key coordinate is a learned intercept for observable
        # actuator/view outcomes, shared across all experimental variants.
        scale = math.sqrt(q.shape[-1]+1)
        decoder_q = nn.functional.pad(q, (0, 1), value=scale)
        keys = torch.cat((keys, self.outcome_key(bay[:, :, 28:30]).unsqueeze(-1)), -1)
        logits = (keys*decoder_q[:, None, None]).sum(-1)/scale
        pair_feat = self.pair_features(agent, bay, ego)
        logits = logits + self.pair_head(pair_feat).diagonal(dim1=-2, dim2=-1)
        moving = agent[idx, ego, 5]
        alternatives = mask[:, 1:].sum(1).clamp_min(1).to(q.dtype)
        stay = self.stay(q).squeeze(1)+(1-moving)*self.mode_bias[0]+moving*(self.mode_bias[1]+.5*alternatives.log())
        logits = torch.cat((stay[:, None], logits.flatten(1)), -1)
        return logits.float().masked_fill(~mask, -1e9)


class Critic(nn.Module):
    def __init__(self, d=32, heads=4):
        super().__init__()
        self.agent = nn.Linear(AGENT_DIM, d)
        self.bay = nn.Linear(BAY_DIM, d)
        self.context = GatedAttention(d, heads)
        self.pool = nn.Linear(d, 1)
        self.value = nn.Sequential(nn.Linear(d+3, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, agents, bays, privileged):
        tokens = self.context(torch.cat((self.agent(agents), self.bay(bays)), dim=1))
        weights = self.pool(tokens).softmax(dim=1)
        return self.value(torch.cat(((tokens*weights).sum(1), privileged), -1)).squeeze(-1)


class Model(nn.Module):
    def __init__(self, share_intention=True):
        super().__init__()
        self.actor = Actor(share_intention=share_intention)
        self.critic = Critic()

