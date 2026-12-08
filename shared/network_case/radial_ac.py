"""Balanced constant-PQ radial AC backward/forward sweep.

This is a steady-state circuit solver, not OPF or an operational feasibility
certificate. Callers must check the physical reference source's P/Q limits.
Only series impedances are supported. Node shunts must be represented by
source_gs_mw/source_bs_mvar (or gs_mw/bs_mvar, gs_pu/bs_pu); omission means zero.
Nonzero node shunts and line charging are rejected.
"""
from collections import deque
import numpy as np


def solve_radial(network, net_p_mw, net_q_mvar, reference_bus=1,
                 reference_voltage=1.0 + 0j, tolerance=1e-12, max_iterations=200):
    nodes = network['nodes']
    shunt_keys = ('source_gs_mw', 'source_bs_mvar', 'gs_mw', 'bs_mvar',
                  'gs_pu', 'bs_pu')
    if any(float(node.get(key, 0.0)) != 0.0 for node in nodes for key in shunt_keys):
        raise ValueError('Nonzero node shunts are unsupported')
    ids = [int(n['bus']) for n in nodes]
    index = {b: i for i, b in enumerate(ids)}
    root = index[reference_bus]
    base = float(network['base_mva'])
    branches = [b for b in network['branches'] if b['status'] == 1]
    if len(branches) != len(ids) - 1:
        raise ValueError('Requires one connected radial component')
    if any(float(b.get('b_pu', 0.0)) != 0 for b in branches):
        raise ValueError('Nonzero line charging is unsupported')
    adj = [[] for _ in ids]
    for e, b in enumerate(branches):
        f, t = index[b['from_bus']], index[b['to_bus']]
        adj[f].append((t, e)); adj[t].append((f, e))
    parent = np.full(len(ids), -1, dtype=int)
    parent_edge = np.full(len(ids), -1, dtype=int)
    order, seen, queue = [], {root}, deque([root])
    while queue:
        i = queue.popleft(); order.append(i)
        for j, e in adj[i]:
            if j not in seen:
                seen.add(j); parent[j] = i; parent_edge[j] = e; queue.append(j)
    if len(seen) != len(ids):
        raise ValueError('Disconnected network')
    z = np.array([b['r_pu'] + 1j*b['x_pu'] for b in branches])
    demand = (np.asarray(net_p_mw, float) + 1j*np.asarray(net_q_mvar, float))/base
    if demand.shape != (len(ids),):
        raise ValueError('Load shape does not match nodes')
    voltage = np.full(len(ids), complex(reference_voltage))
    converged = False
    for iteration in range(1, max_iterations + 1):
        total = np.conj(demand / voltage)
        for i in reversed(order[1:]):
            total[parent[i]] += total[i]
        updated = voltage.copy(); updated[root] = reference_voltage
        for i in order[1:]:
            updated[i] = updated[parent[i]] - z[parent_edge[i]]*total[i]
        change = float(np.max(np.abs(updated - voltage)))
        voltage = updated
        if change <= tolerance:
            converged = True; break
    # Reconstruct currents from Ohm's law at the final voltage, independently of
    # the final backward sum. This makes the nodal residual an actual audit.
    currents = np.empty(len(branches), dtype=complex)
    nodal_current = np.zeros(len(ids), dtype=complex)
    for e, b in enumerate(branches):
        f, t = index[b['from_bus']], index[b['to_bus']]
        currents[e] = (voltage[f] - voltage[t])/z[e]
        nodal_current[f] += currents[e]; nodal_current[t] -= currents[e]
    injections = voltage*np.conj(nodal_current)*base
    residual = injections + demand*base
    nonref = [i for i in range(len(ids)) if i != root]
    reference_s = residual[root]
    losses_s = np.sum(z*np.abs(currents)**2)*base
    return {'voltage': voltage, 'branch_current_pu': currents,
            'branch_ids': [b['branch_id'] for b in branches],
            'reference_s_mva': reference_s, 'losses_s_mva': losses_s,
            'nodal_residual_mva': residual[nonref],
            'max_nodal_residual_mva': float(np.max(np.abs(residual[nonref]))),
            'converged': converged, 'iterations': iteration,
            'last_voltage_change_pu': change}
