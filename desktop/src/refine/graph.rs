//! Boykov–Kolmogorov cut adapted from OpenCV 4.12 gcgraph.hpp.
//! See licenses/GCGraph-LICENSE.txt for the Intel copyright and license.
//! The order of edge insertion, queue operations and orphan repair determines
//! the selected segment when several cuts have equal energy.
use anyhow::{ensure, Result};
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, Ordering},
};

pub(super) struct Edge {
    pub i: i32,
    pub j: i32,
    pub weight: f64,
}

// OpenCV RNG(0) and the same two 32-bit draws per double.
pub(super) fn cluster_draws() -> ([u32; 2], [f64; 24]) {
    let mut state = u32::MAX as u64;
    let mut draw = || {
        state = (state as u32 as u64) * 4_164_903_690 + (state >> 32);
        state as u32
    };
    let mut first = [0; 2];
    let mut fractions = [0.; 24];
    for (index, group) in first.iter_mut().zip(fractions.chunks_exact_mut(12)) {
        *index = draw();
        for f in group {
            let bits = (u64::from(draw()) << 32) | u64::from(draw());
            *f = bits as f64 * 5.421010862427522e-20;
        }
    }
    (first, fractions)
}

const ROOT: usize = usize::MAX;
const ORPHAN: usize = ROOT - 1;
#[derive(Default, Clone, Copy)]
struct Node {
    weight: f64,
    first: usize,
    parent: usize,
    depth: usize,
    stamp: usize,
    side: usize,
    active: bool,
}
#[derive(Default, Clone, Copy)]
struct Arc {
    to: usize,
    next: usize,
    capacity: f64,
}
struct Cut {
    nodes: Vec<Node>,
    arcs: Vec<Arc>,
    queue: VecDeque<usize>,
    orphans: Vec<usize>,
    stamp: usize,
}

impl Cut {
    fn activate(&mut self, i: usize) {
        if !self.nodes[i].active {
            self.nodes[i].active = true;
            self.queue.push_back(i);
        }
    }
    fn grow(&mut self) -> Option<usize> {
        while let Some(&i) = self.queue.front() {
            let v = self.nodes[i];
            let mut edge = if v.parent == 0 { 0 } else { v.first };
            while edge != 0 {
                let e = edge;
                edge = self.arcs[e].next;
                if self.arcs[e ^ v.side].capacity == 0. {
                    continue;
                }
                let j = self.arcs[e].to;
                let u = &mut self.nodes[j];
                if u.parent == 0 {
                    u.side = v.side;
                    u.parent = e ^ 1;
                    u.stamp = v.stamp;
                    u.depth = v.depth + 1;
                    self.activate(j);
                } else if u.side != v.side {
                    return Some(e ^ v.side);
                } else if u.depth > v.depth + 1 && u.stamp <= v.stamp {
                    u.parent = e ^ 1;
                    u.stamp = v.stamp;
                    u.depth = v.depth + 1;
                }
            }
            self.queue.pop_front();
            self.nodes[i].active = false;
        }
        None
    }

    fn augment(&mut self, link: usize) -> Result<()> {
        let mut flow = self.arcs[link].capacity;
        for dir in [1, 0] {
            let mut i = self.arcs[link ^ dir].to;
            while self.nodes[i].parent != ROOT {
                let e = self.nodes[i].parent;
                flow = flow.min(self.arcs[e ^ dir].capacity);
                i = self.arcs[e].to;
            }
            flow = flow.min(self.nodes[i].weight.abs());
        }
        ensure!(flow > 0. && flow.is_finite(), "Invalid GrabCut flow");
        self.arcs[link].capacity -= flow;
        self.arcs[link ^ 1].capacity += flow;
        for dir in [1, 0] {
            let mut i = self.arcs[link ^ dir].to;
            while self.nodes[i].parent != ROOT {
                let e = self.nodes[i].parent;
                self.arcs[e ^ dir ^ 1].capacity += flow;
                self.arcs[e ^ dir].capacity -= flow;
                if self.arcs[e ^ dir].capacity == 0. {
                    self.nodes[i].parent = ORPHAN;
                    self.orphans.push(i);
                }
                i = self.arcs[e].to;
            }
            self.nodes[i].weight += if dir == 1 { -flow } else { flow };
            if self.nodes[i].weight == 0. {
                self.nodes[i].parent = ORPHAN;
                self.orphans.push(i);
            }
        }
        Ok(())
    }

    fn distance(&mut self, start: usize) -> Option<usize> {
        let mut i = start;
        let mut d = 0;
        loop {
            let v = &mut self.nodes[i];
            if v.stamp == self.stamp {
                d += v.depth;
                break;
            }
            d += 1;
            match v.parent {
                ORPHAN | 0 => return None,
                ROOT => {
                    v.stamp = self.stamp;
                    v.depth = 1;
                    break;
                }
                e => i = self.arcs[e].to,
            }
        }
        let mut depth = d;
        i = start;
        while self.nodes[i].stamp != self.stamp {
            let v = &mut self.nodes[i];
            v.stamp = self.stamp;
            v.depth = depth;
            depth -= 1;
            i = self.arcs[v.parent].to;
        }
        Some(d + 1)
    }

    fn repair(&mut self) {
        self.stamp += 1;
        while let Some(i) = self.orphans.pop() {
            let v = self.nodes[i];
            let mut edge = v.first;
            let mut best = 0;
            let mut depth = usize::MAX;
            while edge != 0 {
                let e = edge;
                let arc = self.arcs[e];
                edge = arc.next;
                if self.arcs[e ^ v.side ^ 1].capacity == 0. {
                    continue;
                }
                let u = self.nodes[arc.to];
                if u.side != v.side || u.parent == 0 {
                    continue;
                }
                if let Some(d) = self.distance(arc.to) {
                    if d < depth {
                        best = e;
                        depth = d;
                    }
                }
            }
            self.nodes[i].parent = best;
            if best != 0 {
                self.nodes[i].stamp = self.stamp;
                self.nodes[i].depth = depth;
                continue;
            }
            self.nodes[i].stamp = 0;
            edge = v.first;
            while edge != 0 {
                let e = edge;
                let j = self.arcs[e].to;
                edge = self.arcs[e].next;
                let u = self.nodes[j];
                if u.side != v.side || u.parent == 0 {
                    continue;
                }
                if self.arcs[e ^ v.side ^ 1].capacity != 0. {
                    self.activate(j);
                }
                if u.parent < ORPHAN && self.arcs[u.parent].to == i {
                    self.nodes[j].parent = ORPHAN;
                    self.orphans.push(j);
                }
            }
        }
    }
}

pub(super) fn solve(
    costs: &[[f64; 2]],
    edges: &[Edge],
    mask: &mut [u8],
    stop: &AtomicBool,
) -> Result<()> {
    let mut cut = Cut {
        nodes: vec![],
        arcs: vec![],
        queue: VecDeque::new(),
        orphans: vec![],
        stamp: 0,
    };
    let n = costs.len();
    cut.nodes.try_reserve_exact(n)?;
    cut.queue.try_reserve_exact(n)?;
    cut.orphans.try_reserve_exact(n)?;
    cut.arcs.try_reserve_exact(2 * edges.len() + 2)?;
    cut.arcs.resize(2, Arc::default());
    for (i, &[a, b]) in costs.iter().enumerate() {
        let weight = a - b;
        let mut v = Node {
            weight,
            ..Node::default()
        };
        if weight != 0. {
            v.parent = ROOT;
            v.depth = 1;
            v.side = usize::from(weight < 0.);
            v.active = true;
            cut.queue.push_back(i);
        }
        cut.nodes.push(v);
    }
    for e in edges {
        for (src, dst) in [(e.i, e.j), (e.j, e.i)] {
            let head = &mut cut.nodes[src as usize].first;
            let next = *head;
            *head = cut.arcs.len();
            cut.arcs.push(Arc {
                to: dst as usize,
                next,
                capacity: e.weight,
            });
        }
    }
    while let Some(link) = cut.grow() {
        if cut.stamp.is_multiple_of(256) {
            ensure!(!stop.load(Ordering::Relaxed), "Stopped");
        }
        cut.augment(link)?;
        cut.repair();
    }
    for (m, v) in mask.iter_mut().zip(cut.nodes) {
        *m = u8::from(v.side == 0);
    }
    Ok(())
}
