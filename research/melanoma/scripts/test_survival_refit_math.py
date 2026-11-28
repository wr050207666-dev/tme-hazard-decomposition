"""Check accelerated loss against the existing scSurv implementation."""
import unittest
import numpy as np
import torch
from refit_scsurv_survival import EfronLoss
from scsurv.exp import scSurvExperiment


class SurvivalRefitMath(unittest.TestCase):
    def compare(self,t,e,subset):
        torch.manual_seed(123)
        eta=torch.randn(len(t),requires_grad=True)
        # BulkDataManager converts survival times to float32 in actual training.
        time=torch.tensor(t,dtype=torch.float32);event=torch.tensor(e,dtype=torch.float32)
        indices=torch.tensor(subset,dtype=torch.long)
        original=scSurvExperiment.calc_hazard_loss_beta_z(None,eta,time,event,indices,"efron")[0]
        expected_gradient=torch.autograd.grad(original,eta)[0]
        copy=eta.detach().clone().requires_grad_()
        actual=EfronLoss(np.asarray(t)[subset],np.asarray(e)[subset])(copy[indices])
        actual_gradient=torch.autograd.grad(actual,copy)[0]
        self.assertAlmostEqual(original.item(),actual.item(),places=4)
        torch.testing.assert_close(expected_gradient,actual_gradient,atol=2e-6,rtol=2e-5)

    def test_unique_times(self):
        self.compare([3,9,6,15,1,7],[1,0,1,1,0,1],[0,1,2,3,4,5])

    def test_ties_and_censoring(self):
        self.compare([3,3,3,5,5,8,9],[1,1,0,1,1,0,1],[0,1,2,3,4,5,6])

    def test_patient_bootstrap_multiplicity(self):
        self.compare([1,3,3,5,8,9],[1,1,0,1,0,1],[0,0,1,1,2,3,5,5])

    def test_cox_constant_shift_invariance(self):
        loss=EfronLoss([1,2,3,3,5],[1,0,1,1,0]);eta=torch.tensor([-.3,.1,.5,.6,-.4])
        self.assertAlmostEqual(loss(eta).item(),loss(eta+100).item(),places=4)

    def test_neural_state_reference_contrast_shift_invariance(self):
        beta=np.array([-.5,.2,.8,1.3]);groups=np.array([0,0,1,1])
        def contrasts(values):
            return np.array([values[groups==k].mean()-values.mean() for k in [0,1]])
        np.testing.assert_allclose(contrasts(beta),contrasts(beta+500),atol=1e-12)


if __name__=="__main__":
    unittest.main(verbosity=2)
