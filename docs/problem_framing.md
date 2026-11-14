# Problem framing

**Stakeholder:** E-commerce growth and customer-experience teams.  
**Decision supported:** Which browsing sessions should receive additional assistance, product guidance or another low-cost engagement action?  
**Prediction unit:** One website browsing session.  
**Target:** `Revenue` (True = purchase; False = no purchase).  
**Task:** Binary classification.  
**Primary evaluation metric:** ROC-AUC for ranking sessions across thresholds, complemented by recall, precision and F1 because purchase sessions are the minority class.  
**Business constraint:** Avoid unnecessary discounts and avoid overwhelming visitors with interventions. The operating threshold should ultimately reflect campaign cost, intervention capacity and the value of a conversion.

**Limitations:** One website's historical data; observational associations are not causal effects; the dataset's PageValues feature needs a strict availability/leakage review before real-time use.
