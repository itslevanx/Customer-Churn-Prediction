import json
import math
import threading
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import numpy as np
import pandas as pd
from churn.data import generate
from churn.schema import FEATURES, FIELDS, TARGET, validate
from churn.model import fit, split, explain, choose_threshold
from app import create_server


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.background, cls.threshold, cls.report, cls.df = fit()
        cls.profile = {k: spec['default'] for k, spec in FIELDS.items()}

    def test_data_reproducible(self):
        pd.testing.assert_frame_equal(self.df,generate())
        self.assertEqual(list(self.df), FEATURES+[TARGET])
        self.assertNotIn(TARGET, FEATURES)
        self.assertEqual(len(self.df),6000)
        self.assertTrue(.2 < self.df[TARGET].mean() < .8)

    def test_split_has_no_overlapping_rows(self):
        tr,va,te=split(self.df)
        self.assertEqual((len(tr),len(va),len(te)),(3600,1200,1200))
        self.assertFalse(set(tr.index)&set(va.index))
        self.assertFalse(set(tr.index)&set(te.index))
        self.assertFalse(set(va.index)&set(te.index))
        self.assertAlmostEqual(self.df[TARGET].mean(),te[TARGET].mean(),places=2)

    def test_test_metrics_above_baseline_but_not_perfect(self):
        actual=self.report['model']
        self.assertGreater(actual['roc_auc'],self.report['baseline']['roc_auc'])
        self.assertGreater(actual['average_precision'],self.report['baseline']['average_precision'])
        self.assertLess(actual['roc_auc'],.95)
        self.assertEqual(sum(map(sum,actual['confusion'])),1200)
        self.assertLess(actual['brier'],self.report['baseline']['brier'])

    def test_threshold_is_validation_only(self):
        tr,va,_=split(self.df)
        p=self.pipeline.predict_proba(va[FEATURES])[:,1]
        self.assertAlmostEqual(self.threshold,choose_threshold(va[TARGET],p))

    def test_explanation_is_exact(self):
        for profile in [self.profile, self.df[FEATURES].iloc[10].to_dict(), self.df[FEATURES].iloc[17].to_dict()]:
            result=explain(self.pipeline,self.background,profile)
            self.assertAlmostEqual(result['base_logit']+sum(v['value'] for v in result['contributions']),result['logit'],places=10)
            self.assertAlmostEqual(1/(1+math.exp(-result['logit'])),result['probability'],places=10)
            model_score=self.pipeline.decision_function(pd.DataFrame([profile]))[0]
            self.assertAlmostEqual(model_score,result['logit'],places=10)

    def test_rejects_invalid_profiles(self):
        for invalid in [self.profile|{'tenure_months':0},self.profile|{'tenure_months':True},self.profile|{'tenure_months':10**400},self.profile|{'contract':'invalid'},self.profile|{TARGET:1},self.profile|{'monthly_fee':float('nan')},self.profile|{'support_tickets':1.5}]:
            with self.assertRaises(ValueError): validate(invalid)

    def test_risk_direction(self):
        good=self.profile|{'tenure_months':60,'support_tickets':0,'late_payments':0,'contract':'biennial','autopay':'yes','outage_hours':0,'usage_change':20}
        bad=self.profile|{'tenure_months':1,'support_tickets':6,'late_payments':5,'contract':'monthly','autopay':'no','outage_hours':35,'usage_change':-55}
        self.assertLess(explain(self.pipeline,self.background,good)['probability'],explain(self.pipeline,self.background,bad)['probability'])


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=create_server(0)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.base='http://127.0.0.1:'+str(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join(timeout=3)

    def test_report_and_assets(self):
        with urlopen(self.base+'/') as r:
            self.assertIn(b'RETAIN',r.read())
            self.assertIn("default-src 'self'",r.headers['Content-Security-Policy'])
        with urlopen(self.base+'/api/report') as r:
            self.assertEqual(json.load(r)['dataset']['customers'],6000)
        with urlopen(self.base+'/api/data.csv') as r:
            self.assertIn('attachment',r.headers['Content-Disposition'])
            self.assertEqual(len(r.read().splitlines()),6001)
        with self.assertRaises(HTTPError) as err:
            urlopen(self.base+'/../README.md')
        self.assertEqual(err.exception.code,404)

    def test_local_host_and_origin(self):
        query=Request(self.base+'/api/report',headers={'Host':'externo.example'})
        with self.assertRaises(HTTPError) as err: urlopen(query)
        self.assertEqual(err.exception.code,403)
        query=Request(self.base+'/api/predict',data=b'{}',headers={'Content-Type':'application/json','Origin':'https://externo.example'})
        with self.assertRaises(HTTPError) as err: urlopen(query)
        self.assertEqual(err.exception.code,403)

    def test_predict(self):
        profile={k:v['default'] for k,v in FIELDS.items()}
        query=Request(self.base+'/api/predict',data=json.dumps(profile).encode(),headers={'Content-Type':'application/json'})
        with urlopen(query) as r:
            result=json.load(r)
            self.assertTrue(0<=result['probability']<=1)
            self.assertEqual(len(result['contributions']),9)
        bad=Request(self.base+'/api/predict',data=b'{"late_payments":999}',headers={'Content-Type':'application/json'})
        with self.assertRaises(HTTPError) as err: urlopen(bad)
        self.assertEqual(err.exception.code,400)
        huge=profile|{'tenure_months':10**400}
        query=Request(self.base+'/api/predict',data=json.dumps(huge).encode(),headers={'Content-Type':'application/json'})
        with self.assertRaises(HTTPError) as err: urlopen(query)
        self.assertEqual(err.exception.code,400)

if __name__=='__main__': unittest.main()
