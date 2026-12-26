# Daily Market Risk Report
Notional: INR 100,000,000 | Sample: 2018-05-11 to 2026-12-24

## VaR / ES
```
                    method  alpha  horizon_days          VaR           ES  VaR_pct
                Historical   0.95             1 1170361.2132 1528147.4844   0.0117
Parametric-Normal (sample)   0.95             1 1177000.2893 1476005.8472   0.0118
  Parametric-Normal (EWMA)   0.95             1 1141665.6246 1431694.7522   0.0114
              Parametric-t   0.95             1 1135316.0508 1583767.1004   0.0114
         MonteCarlo-normal   0.95             1 1174545.7930 1471065.7721   0.0117
              MonteCarlo-t   0.95             1 1132262.6030 1578765.4852   0.0113
                Historical   0.95            10 3274457.2861 4200945.9627   0.0327
Parametric-Normal (sample)   0.95            10 3722001.7208 4667540.3168   0.0372
  Parametric-Normal (EWMA)   0.95            10 3610263.7001 4527416.3310   0.0361
              Parametric-t   0.95            10 3590184.5847 5008311.3205   0.0359
         MonteCarlo-normal   0.95            10 3714239.9220 4651918.4278   0.0371
              MonteCarlo-t   0.95            10 3580528.7350 4992494.8245   0.0358
                Historical   0.99             1 1668842.2512 2181904.2470   0.0167
Parametric-Normal (sample)   0.99             1 1664653.9703 1907134.9918   0.0166
  Parametric-Normal (EWMA)   0.99             1 1614679.4798 1849880.9911   0.0161
              Parametric-t   0.99             1 1836124.9939 2356031.2164   0.0184
         MonteCarlo-normal   0.99             1 1658477.2565 1901866.7871   0.0166
              MonteCarlo-t   0.99             1 1832231.7746 2349912.3965   0.0183
                Historical   0.99            10 4788617.5633 5579659.2820   0.0479
Parametric-Normal (sample)   0.99            10 5264098.0623 6030890.3795   0.0526
  Parametric-Normal (EWMA)   0.99            10 5106064.8473 5849837.3321   0.0511
              Parametric-t   0.99            10 5806337.0494 7450424.8821   0.0581
         MonteCarlo-normal   0.99            10 5244565.5778 6014230.8533   0.0524
              MonteCarlo-t   0.99            10 5794025.6088 7431075.4749   0.0579
```
## Risk attribution (99% parametric)
```
               weight  marginal_VaR  component_VaR  pct_contribution  risk_to_weight_ratio
Ticker                                                                                    
RELIANCE.NS      0.12        0.0208    249870.0672            0.1501                1.2509
HDFCBANK.NS      0.12        0.0207    248776.4051            0.1494                1.2454
INFY.NS          0.10        0.0276    276161.5672            0.1659                1.6590
TCS.NS           0.10        0.0253    252593.0884            0.1517                1.5174
ITC.NS           0.08        0.0141    112491.2628            0.0676                0.8447
LT.NS            0.08        0.0234    187501.2709            0.1126                1.4080
NIFTYBEES.NS     0.15        0.0164    245529.4190            0.1475                0.9833
GOLDBEES.NS      0.07        0.0094     65615.0272            0.0394                0.5631
LTGILTBEES.NS    0.18        0.0015     26115.8625            0.0157                0.0872
```
## Stress tests
```
                                               pnl     pct    worst_asset          type
scenario                                                                               
GFC 2008                             -2.553882e+07 -0.2554   NIFTYBEES.NS    historical
Taper Tantrum 2013                    1.508275e+05  0.0015    HDFCBANK.NS    historical
IL&FS 2018                           -7.778727e+06 -0.0778   NIFTYBEES.NS    historical
COVID crash 2020                     -2.580824e+07 -0.2581   NIFTYBEES.NS    historical
Rate-hike cycle 2022                 -7.555111e+06 -0.0756        INFY.NS    historical
Equity -20%                          -1.421693e+07 -0.1422    RELIANCE.NS  hypothetical
Rates +200bp                         -2.556000e+06 -0.0256  LTGILTBEES.NS  hypothetical
Equity -20% + Rates +200bp + INR -5% -1.642293e+07 -0.1642    RELIANCE.NS  hypothetical
Volatility spike (2x vol)            -3.329308e+06 -0.0333          (all)  hypothetical
```
## Backtest
```
                    days  expected_exceptions  exceptions  exception_rate  kupiec_LR  kupiec_p  christoffersen_LR  christoffersen_p  cond_coverage_p basel_zone_last250  avg_var_pct verdict
method       alpha                                                                                                                                                                          
historical   0.95   1771                88.55         102          0.0576     2.0545    0.1518             5.7054            0.0169           0.0207                n/a       0.0115    FAIL
parametric   0.95   1771                88.55          80          0.0452     0.8969    0.3436             2.7914            0.0948           0.1582                n/a       0.0133    PASS
parametric_t 0.95   1771                88.55          89          0.0503     0.0024    0.9609             4.0328            0.0446           0.1330                n/a       0.0129    FAIL
ewma         0.95   1771                88.55          87          0.0491     0.0287    0.8654             0.1291            0.7193           0.9241                n/a       0.0122    PASS
monte_carlo  0.95   1771                88.55          92          0.0519     0.1398    0.7085             4.9730            0.0257           0.0776                n/a       0.0127    FAIL
historical   0.99   1771                17.71          24          0.0136     2.0310    0.1541             0.6598            0.4166           0.2604             yellow       0.0208    PASS
parametric   0.99   1771                17.71          33          0.0186    10.6307    0.0011             0.2112            0.6458           0.0044             yellow       0.0189    FAIL
parametric_t 0.99   1771                17.71          21          0.0119     0.5827    0.4453             0.5043            0.4776           0.5807              green       0.0208    PASS
ewma         0.99   1771                17.71          33          0.0186    10.6307    0.0011             0.2112            0.6458           0.0044              green       0.0173    FAIL
monte_carlo  0.99   1771                17.71          21          0.0119     0.5827    0.4453             0.5043            0.4776           0.5807              green       0.0208    PASS
```
