"""Independent full-matrix oracle and saved MATLAB likelihood regression."""
import numpy as np
from scipy.special import logsumexp
from ccm.data import load_dataset, allowed_next
from ccm.sr import initial_representation, initial_values, sr_likelihood, simulate_sr


def test_goal_column_matches_full_matrix_and_saved_output():
    d = load_dataset()
    allowed = allowed_next(d.mazes)
    alpha, gamma = d.params['SR'][0]
    m = initial_representation(gamma, d.train_T)
    np.testing.assert_allclose(m[:,33], initial_values(gamma, d.train_T), atol=2e-14)
    result = sr_likelihood(d.trajectories[0], d.mazes, alpha, gamma, d.train_T, allowed)
    # Oracle explicitly updates all 10,000 entries, without calling the scorer.
    for maze in range(3):
        for trial in range(10):
            path = d.trajectories[0,maze,trial]
            expected = [0.]
            for state, nxt in zip(path[:-1], path[1:]):
                neighbors = allowed[maze,state]
                neighbors = neighbors[neighbors>=0]
                values = m[:,33]
                expected.append(values[nxt]-logsumexp(values[neighbors]))
                indicator = np.zeros(100); indicator[state] = 1
                m[state] += alpha*(indicator+gamma*m[nxt]-m[state])
                if nxt == 33:
                    break
            np.testing.assert_allclose(result.step_ll[maze,trial], expected, atol=2e-13)
    np.testing.assert_allclose(result.trial_ll, d.stored_ll['SR'][0], atol=1e-4, rtol=0)


def test_first_goal_truncation_and_carry_over():
    d = load_dataset()
    cut = np.empty((2,10),dtype=object)
    for ix in np.ndindex(cut.shape):
        path = d.trajectories[0][ix]
        goals = np.flatnonzero(path==33)
        cut[ix] = path[:goals[0]+1] if len(goals) else path
    original = sr_likelihood(d.trajectories[0,:2],d.mazes[:2],.4,.8,d.train_T)
    truncated = sr_likelihood(cut,d.mazes[:2],.4,.8,d.train_T)
    np.testing.assert_array_equal(original.trial_ll,truncated.trial_ll)
    reset = sr_likelihood(cut[1:2],d.mazes[1:2],.4,.8,d.train_T)
    assert not np.allclose(original.trial_ll[1], reset.trial_ll[0])


def test_generator_equals_independent_full_matrix_simulator():
    d = load_dataset()
    mazes = d.mazes[:2]
    allowed = allowed_next(mazes)
    alpha,gamma,seed=.4,.8,719
    actual = simulate_sr(mazes,alpha,gamma,d.train_T,seed,max_steps=45,allowed=allowed)
    rng=np.random.RandomState(seed)
    m=initial_representation(gamma,d.train_T)
    for maze in range(2):
        for trial in range(10):
            state=int(np.flatnonzero(mazes[maze].ravel()==trial+1)[0])
            path=[state]
            for _ in range(45):
                neighbors=allowed[maze,state]; legal=neighbors>=0
                logits=m[neighbors[legal],33]
                weights=np.exp(logits-logits.max());weights/=weights.sum()
                next_state=int(neighbors[legal][np.searchsorted(np.cumsum(weights),rng.random_sample())])
                indicator=np.zeros(100);indicator[state]=1
                m[state]+=alpha*(indicator+gamma*m[next_state]-m[state])
                path.append(next_state);state=next_state
                if state==33:break
            np.testing.assert_array_equal(actual[maze,trial],path)
