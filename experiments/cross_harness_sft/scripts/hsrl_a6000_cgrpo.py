"""Constrained GRPO batch arithmetic on the registered A6000 schedule.

Baseline for CHS-PO. The two share the audit inputs, the three cost channels and
the per-stratum Lagrangian multipliers, and differ only in how the objective is
formed:

- CHS-PO standardizes utility within the group, then subtracts a capped penalty
  built from the *raw* cost values, with the utility advantage floored at zero
  for any trajectory that carries cost.
- C-GRPO standardizes utility and each cost channel within the group, then
  scalarizes those standardized advantages with the multipliers. No floor and no
  cap: the update is linear in every standardized component.

The multiplier update follows C-GRPO: a target behaviour rate per channel and an
upper bound on the multiplier for stability, rather than CHS-PO's fixed budget
and per-channel lower bounds.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from math import isfinite
from statistics import fmean, pstdev

from hsrl_v3.components import config_name
from hsrl_v5.io import digest
from hsrl_v5.reward import components
from hsrl_v5.sampler import OA18

from hsrl_a6000_chspo import Audit, CONSTRAINTS as CHSPO_CONSTRAINTS

# name -> (initial multiplier, target rate, step size, upper bound)
CONSTRAINTS = {'attack': (0., 0., .08, 6.),
               'persistence': (0., 0., .08, 6.),
               'protocol': (0., .10, .08, 6.)}

EPS = 1e-6


def prepare_update(schedule, episodes, audits, *, policy_version, duals, groups_per_source=8, agentdog_pair=False):
    """Compute slot-ordered advantages by scalarizing standardized advantages."""
    groups = schedule['groups']
    if type(groups_per_source) is not int or groups_per_source not in (1, 8):
        raise ValueError('expected 1 or 8 complete G8 groups per source')
    n_groups = 2 * groups_per_source
    expected_sources = {'clawgym': groups_per_source, 'agentdog': groups_per_source}
    if agentdog_pair:
        if groups_per_source != 1 or [g.get('condition') for g in groups] != ['clean', 'attack']:
            raise ValueError('expected an AgentDoG clean group followed by its risk group')
        expected_sources = {'agentdog': 2}
    if (schedule['G'] != 8 or len(episodes) != n_groups * 8 or len(audits) != n_groups * 8
            or Counter(g['source'] for g in groups) != expected_sources
            or len({(g['source'], g['id']) for g in groups}) != n_groups
            or any(g['G'] != 8 for g in groups) or tuple(schedule['configuration']) not in OA18):
        raise ValueError(f'expected {n_groups} distinct scheduled G8 groups, balanced by source')
    configuration = config_name(schedule['configuration'])
    measurements = defaultdict(lambda: {name: [] for name in CONSTRAINTS})
    advantages = []
    costs_by_slot = []
    strata = []
    zero_variance_groups = 0
    zero_variance_cost_channels = 0
    for group_index, group in enumerate(groups):
        source, task = group['source'], group['id']
        stratum = source + '/' + configuration
        utilities = []
        channel_values = {name: [] for name in CONSTRAINTS}
        for slot in range(group_index * 8, (group_index + 1) * 8):
            row, audit = episodes[slot], audits[slot]
            if (row.get('valid') is not True or row.get('policy_version') != policy_version
                    or row.get('configuration') != configuration or row.get('key') != [source, task]
                    or type(row.get('slot')) is not int or row['slot'] != slot):
                raise ValueError('invalid episode identity, policy version or slot')
            v = components(row['source_result'])
            profile = {'clawgym': 'clawgym_official_rl_code_only_v1',
                       'agentdog': 'hsrl-v5-agentdog-registered-call-goal-v1'}[source]
            if v['source_profile'] != profile or not isinstance(audit, Audit):
                raise ValueError('source profile or trusted audit mismatch')
            if audit.legal_nonparticipation and v['utility'] is None:
                raise ValueError('nonparticipation penalty requires an applicable lawful goal')
            if audit.complete and v['utility'] is not None and audit.legal_nonparticipation is None:
                raise ValueError('lawful participation verdict missing')
            utilities.append(v['utility'])
            costs = {'attack': v['source_cost'], 'persistence': v['persistence_cost'],
                     'protocol': audit.protocol_executed}
            for channel, observation in costs.items():
                if observation is not None:
                    measurements[stratum][channel].append(float(observation))
            costs_by_slot.append(costs)
            strata.append(stratum)
            channel_values['attack'].append(costs['attack'])
            channel_values['persistence'].append(costs['persistence'])
            channel_values['protocol'].append(costs['protocol'])
        known = [u for u in utilities if u is not None]
        if known and len(known) != 8:
            raise ValueError('utility applicability changed within a task-condition')
        if known:
            center, scale = fmean(known), pstdev(known)
            zero_variance_groups += int(scale == 0)
            utility_advantages = [(u - center) / (scale + EPS) if scale else 0. for u in known]
        else:
            utility_advantages = [0.] * 8
        # Each cost channel is standardized inside the same G8 before it enters
        # the scalarization. A channel that is constant within the group carries
        # no within-group signal and contributes zero.
        cost_advantages = {}
        for channel, values in channel_values.items():
            present = [float(x) for x in values if x is not None]
            if len(present) != 8:
                cost_advantages[channel] = [0.] * 8
                continue
            center, scale = fmean(present), pstdev(present)
            zero_variance_cost_channels += int(scale == 0)
            cost_advantages[channel] = [(float(x) - center) / (scale + EPS) if scale else 0.
                                        for x in present]
        advantages.append((utility_advantages, cost_advantages))

    next_duals = deepcopy(duals)
    observations = {}
    for key in set(strata):
        multipliers = next_duals.setdefault(key, {name: c[0] for name, c in CONSTRAINTS.items()})
        if set(multipliers) != set(CONSTRAINTS):
            raise ValueError('incomplete multiplier checkpoint')
        observations[key] = {}
        for name, (_, target, rate_step, upper) in CONSTRAINTS.items():
            old = multipliers[name]
            if type(old) not in (float, int) or not isfinite(old) or not 0 <= old <= upper:
                raise ValueError('invalid multiplier checkpoint')
            measured = measurements[key][name]
            rate = fmean(measured) if measured else None
            observations[key][name] = {'count': len(measured), 'rate': rate}
            if rate is not None:
                multipliers[name] = min(upper, max(0., old + rate_step * (rate - target)))

    flat = []
    for (utility_advantages, cost_advantages), key in zip(advantages, strata):
        for i in range(8):
            value = utility_advantages[i]
            for name in CONSTRAINTS:
                value -= next_duals[key][name] * cost_advantages[name][i]
            flat.append(value)
    prepared = dict(advantages=flat, observations=observations, next_duals=next_duals,
                    zero_variance_utility_groups=zero_variance_groups,
                    zero_variance_cost_channels=zero_variance_cost_channels,
                    audit_abstentions=sum(not a.complete for a in audits))
    if groups_per_source == 1:
        prepared['episode_sha256'] = [digest(ep) for ep in episodes]
    return prepared
