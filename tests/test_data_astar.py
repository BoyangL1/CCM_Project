"""Source-indexing and shortest-path edge cases with independent graph checks."""
import unittest
from collections import deque
import numpy as np
from ccm.astar import path, path_length, distance
from ccm.data import load_dataset, allowed_next, iter_trials


class DataAndAstarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds=load_dataset()

    def test_source_counts_and_preserved_failures(self):
        self.assertEqual(self.ds.trajectories.shape,(18,25,10))
        self.assertEqual(np.sum(self.ds.success==0),228)
        self.assertEqual(self.ds.goal,33)
        trials=list(iter_trials(self.ds))
        self.assertEqual(sum(t.start!=t.design_start for t in trials),36)
        self.assertEqual(sum(t.success==1 and 33 not in t.states for t in trials),39)

    def test_allowed_actions_and_every_recorded_transition(self):
        nxt=allowed_next(self.ds.mazes)
        self.assertEqual(nxt.shape,(25,100,4))
        self.assertEqual(nxt[0,0,0],-1)
        self.assertEqual(nxt[0,0,1],1)
        for t in iter_trials(self.ds):
            for a,b in zip(t.states[:-1],t.states[1:]):
                self.assertIn(b,nxt[t.maze-1,a])

    def test_node_edge_conventions(self):
        maze=np.zeros((3,3))
        self.assertEqual(distance(maze,0,8),4)
        self.assertEqual(path_length(maze,0,8),5)
        self.assertEqual(path(maze,4,4),[4])
        self.assertEqual(distance(maze,4,4),0)

    def test_obstacle_detour_and_no_route(self):
        maze=np.zeros((3,3));maze[:2,1]=-1
        self.assertEqual(distance(maze,0,2),6)
        route=path(maze,0,2)
        self.assertEqual((route[0],route[-1]),(0,2))
        self.assertTrue(all(maze.flat[s]>=0 for s in route))
        maze[2,1]=-1
        self.assertIsNone(path(maze,0,2))
        self.assertTrue(np.isinf(path_length(maze,0,2)))
        self.assertIsNone(path(maze,1,2))

    def test_against_independent_bfs(self):
        for maze in self.ds.mazes:
            distances={33:0};queue=deque([33])
            while queue:
                s=queue.popleft();y,x=divmod(s,10)
                for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
                    ny,nx=y+dy,x+dx
                    if 0<=ny<10 and 0<=nx<10 and maze[ny,nx]>=0:
                        target=ny*10+nx
                        if target not in distances:
                            distances[target]=distances[s]+1;queue.append(target)
            for start in [0,9,33,90,99]:
                if maze.flat[start]>=0:
                    self.assertEqual(distance(maze,start),distances.get(start,np.inf))


if __name__=='__main__':unittest.main()
