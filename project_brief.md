Main "Regime-Shift: Macro-Aware Tactical Asset Allocation Engine" naam ka ek 
quant finance capstone project bana raha hoon. Iska Phase 1 (Data Pipeline) 
banane mein meri madad karo.

Requirements:
1. yfinance library use karke daily price data pull karo kam se kam 3 assets 
   ke liye jo alag-alag asset classes represent karte hain:
   - Equity: NSE index (^NSEI - Nifty 50)
   - Gold: GLD ya gold ETF/futures ticker
   - Bonds: kisi Indian govt bond ETF ya proxy (agar available na ho to 
     US bond ETF jaise AGG use karke bata dena ki ye ek proxy hai)
2. Kam se kam last 8-10 saal ka daily data lo (taaki 2016, 2020, 2022 jaise 
   turbulent periods cover ho jayein)
3. India VIX (^INDIAVIX) bhi pull karo — ye baad mein volatility feature ke 
   liye use hoga
4. Sab assets ko ek common date index pe align karo (missing dates / holidays 
   handle karo, NaN values ko sensibly drop/forward-fill karo — aur bata do 
   ki tumne kya choice ki aur kyun)
5. Prices ko log returns mein convert karo (simple returns bhi dikhado but 
   log returns primary rakho, kyunki ye additive across time hote hain)
6. Sabhi assets ke price series aur return series ko plot karo (matplotlib), 
   alag-alag subplots mein

Output: Ek clean pandas DataFrame jisme columns hon prices (per asset) aur 
returns (per asset), date-indexed. Code Python script/notebook cell format 
mein do, comments ke saath.

Is stage ka deliverable: Ek working data-loading function/script jo raw se 
clean aligned price+return DataFrame de, plus visual sanity-check plots.
Main apne "Regime-Shift" capstone project ke Phase 2 (Feature Engineering) pe 
kaam kar raha hoon. Phase 1 mein maine [X] assets ka daily price + log-return 
data clean kar liya hai (attached/paste karunga), plus India VIX ka data hai.

Ab mujhe aise features chahiye jo market ke "state" (calm vs stressed) ko 
numerically describe karein, taaki Phase 3 mein ek HMM inhe consume kar sake:

1. Momentum features — rolling windows (jaise 5-din, 21-din, 63-din) ka 
   cumulative/average return, taaki pata chale market short/medium/long term 
   mein trending up ya down hai
2. Volatility features — rolling standard deviation of returns (same windows 
   pe), plus India VIX ko bhi ek direct feature ke roop mein include karo
3. Optional: rolling drawdown feature (current price kitna neeche hai apne 
   recent peak se) — ye Crisis regime detect karne mein helpful hota hai

IMPORTANT constraint: Ye sab rolling features SIRF past data use karke 
calculate hone chahiye (rolling window hamesha peeche dekhta hai, aage nahi) 
— koi bhi centered rolling window ya future-looking calculation mat karna, 
warna ye lookahead bias ban jayega.

Iske baad:
- Feature matrix banao (rows = dates, columns = features), NaN wali starting 
  rows (jo rolling window ke warmup ke wajah se aati hain) ko drop karo
- 2020 (COVID crash) aur 2022 ke periods pe apne volatility feature ko plot 
  karke dikhao ki wo spike ho raha hai un dates pe — ye sanity check hai

Is stage ka deliverable: Ek feature-engineering function jo raw price/return 
data leke ek clean, NaN-free feature matrix return kare, plus sanity-check 
plots jo dikhayein features 2020/2022 mein sahi behave kar rahe hain.
Main apne "Regime-Shift" capstone project ke Phase 3 (HMM Regime Classifier) 
pe hoon. Mere paas ab ek clean feature matrix hai (momentum + volatility + 
VIX features, rolling windows se banaya hua — attach/paste kar raha hoon).

Mujhe hmmlearn library use karke ek Gaussian HMM banana hai jo 3 hidden 
states detect kare (Bull / Bear / Crisis).

Requirements:
1. Features ko z-score normalize karo (StandardScaler) — pehle poore dataset 
   pe demo ke liye theek hai, but bata do ki Phase 4 (walk-forward) mein isko 
   sirf training data pe fit karna hoga
2. hmmlearn.hmm.GaussianHMM use karke n_components=3 fit karo. Explain karo 
   covariance_type ("diag" vs "full") ka trade-off aur konsa start karne ke 
   liye better hai (kam data/features ke saath)
3. Model se hidden_states nikalo (Viterbi algorithm se, predict() method)
4. States ko naam do: jis state ka average volatility feature sabse zyada 
   hai wo "Crisis", jis state ka average momentum sabse positive hai wo 
   "Bull", baaki "Bear" — is logic ko code mein implement karo, hardcode mat 
   karo state numbers
5. Transition probability matrix print karo (model.transmat_) aur explain 
   karo ki iska matlab kya hai (e.g. Crisis se Bull mein switch hone ka 
   probability kitna hai)
6. Price chart pe colored background bands overlay karo har regime ke liye 
   (matplotlib axvspan use karke), taaki visually check ho sake ki regimes 
   2020/2022 jaise known crisis periods se match kar rahe hain ya nahi

Is stage ka deliverable: Fitted HMM model, per-day regime labels (named, not 
just numbers), transition matrix, aur price-chart-with-regime-overlay plot.
Main apne "Regime-Shift" capstone ke Phase 4 (Walk-Forward Validation) pe 
hoon. Abhi tak maine ek HMM poore dataset pe ek baar fit kiya tha (demo ke 
liye) — ab usko sahi, leakage-free tareeke se karna hai.

Context: Lookahead bias is project ka sabse critical risk hai — agar mera 
model kisi bhi tareeke se future data "dekh" leta hai training ke time, to 
mera backtest fake accha dikhega but real trading mein fail hoga.

Mujhe ek walk-forward validation harness chahiye:

1. Data ko sequential windows mein todo — jaise: pehle 3 saal training window, 
   agla 6 mahina test window, phir window ko 6 mahine aage slide karo, repeat 
   (expanding ya rolling window dono explain karo, aur bata do konsa is 
   project ke liye better hai)
2. Har training window ke andar:
   - StandardScaler ko SIRF training window ke data pe .fit() karo
   - HMM ko SIRF training window ke data pe fit karo (naya HMM, scratch se, 
     har window ke liye — pichhle window ka model reuse mat karo)
   - Fitted scaler + HMM ko test window pe apply (.transform() / .predict()) 
     karo — test window ka koi data fitting mein use na ho
3. Sab test windows ke regime predictions ko jodo (concatenate) taaki final 
   mein poore dataset ke liye ek continuous regime label series ban jaye, 
   jisme har din ka label sirf uss din tak ke past data se aaya ho
4. Ek explicit assertion/check likho jo confirm kare: kisi bhi date T ka 
   regime label calculate karne mein date T ke baad ka koi bhi data use nahi 
   hua (jaise, training window ka end date hamesha test window ke start date 
   se pehle hona chahiye — is check ko code mein assert karo)
5. Is walk-forward version ke regime labels ko Phase 3 wale "all-data" fit ke 
   regime labels se compare karo — different hain kya? Kahan differ karte 
   hain? (Ye interesting hoga — different lagna normal hai)

Is stage ka deliverable: Ek walk_forward_hmm() function jo leakage-free 
regime labels de poore dataset ke liye, plus proof/assertions ki koi 
lookahead nahi hui.
Main apne "Regime-Shift" capstone ke Phase 5 (Portfolio Optimization) pe 
hoon. Mere paas ab (walk-forward se) leakage-free daily regime labels hain 
(Bull/Bear/Crisis) aur meri asset universe hai [list karo — jaise Nifty, 
Gold, Bonds].

Mujhe cvxpy use karke, har regime ke liye alag optimal portfolio weights 
nikalne hain:

1. Har regime ke liye alag optimization objective define karo:
   - Bull: Sharpe ratio maximize karo (ya risk-adjusted return)
   - Bear: kuch defensive objective (jaise return maximize karo given ek 
     volatility cap)
   - Crisis: portfolio volatility minimize karo (min-variance)
   Explain karo cvxpy mein convex objective aur constraints kaise likhte hain 
   (weights sum to 1, no negative weights / no short-selling assume karo 
   unless bataya jaye, per-asset max weight cap jaise 60% taaki concentration 
   na ho)
2. Har regime ke covariance matrix aur expected returns nikalne ke liye 
   sirf uss regime ke dino ka historical return data use karo (rolling/
   trailing window se, phir se — koi future data nahi)
3. Ek function banao jo current detected regime le, aur uss regime ke liye 
   pehle se solve kiya hua (ya on-the-fly solve kiya hua) optimal weight 
   vector return kare
4. Weights ko day-by-day plot karo (stacked area chart) taaki dikhe ki 
   portfolio composition time ke saath regime ke hisaab se kaise shift ho 
   raha hai

Is stage ka deliverable: get_optimal_weights(regime, returns_window) function 
jo cvxpy solve karke weights de, plus ek time series jisme har din ke liye 
regime-based target weights hon, plus visualization.
Main apne "Regime-Shift" capstone ke Phase 6 (Final Backtest) pe hoon. Mere 
paas:
- Walk-forward, leakage-free daily regime labels
- Har din ke liye regime-based target portfolio weights (cvxpy se)

Ab mujhe poora backtest chahiye:

1. Ek backtesting loop banao jo daily portfolio value track kare:
   - Jab regime change ho (aur sirf tab), portfolio ko naye target weights 
     pe rebalance karo
   - Har rebalance pe transaction cost lagao: 5-10 basis points (0.05%-0.10%) 
     total traded value pe (turnover-based cost)
   - Rebalance na hone wale dino pe weights naturally drift karenge asset 
     returns ke hisaab se — isko bhi correctly model karo
2. Do baseline/benchmark strategies bhi same period pe backtest karo:
   - Static 60/40 (60% equity, 40% bonds, kabhi rebalance nahi... ya sirf 
     periodic rebalance, bata do)
   - Equal-weight portfolio (sab assets barabar %, periodic rebalance)
3. Teeno strategies (Dynamic Regime, 60/40, Equal-weight) ke liye calculate 
   karo:
   - Sharpe ratio, Sortino ratio
   - Max Drawdown
   - Calmar ratio
   - Annualized return aur volatility
   - Turnover (kitna trading hua total)
4. Equity curves (portfolio value over time) teeno strategies ki ek hi chart 
   pe plot karo, comparison ke liye
5. Ek version with transaction costs aur ek without dikhao side-by-side, 
   taaki dikhe ki costs kitna impact daalte hain

Is stage ka deliverable: Poora backtest engine, comparison table (metrics x 
strategies), aur equity curve chart.
Main apna "Regime-Shift" capstone project finalize kar raha hoon. Maine ye 
sab already bana liya hai: data pipeline, feature engineering, walk-forward 
HMM regime classifier, cvxpy portfolio optimization, aur full backtest with 
transaction costs vs benchmarks (code paste/attach kar raha hoon).

Ab mujhe chahiye:

1. Sab pieces ko ek single, top-to-bottom-runnable Jupyter notebook/script 
   mein organize karo: data → features → regime detection (walk-forward) → 
   optimization → backtest → results. Clear markdown section headers ke 
   saath, taaki koi bhi ise sequentially run kar sake
2. Ek short performance summary table/section banao (Strategy, Sharpe, 
   Sortino, Max Drawdown, Calmar, Turnover) — Dynamic Regime vs 60/40 vs 
   Equal-weight
3. Ek README.md draft karo jisme ho:
   - Project ka one-paragraph summary
   - Key design decisions kyun liye (jaise: 3 regimes kyun na 2 ya 4, 
     kaunse features kyun choose kiye, transaction cost assumption kyun)
   - Setup/run instructions (dependencies, kaise run karein)
   - Results ka short summary aur ek regime-overlay chart ka reference
   - Known limitations (jaise: bond proxy data agar US ETF use kiya, ya 
     transaction cost estimate rough hai, etc.)
4. Code mein har jagah check karo ki koi lookahead bias to nahi reh gaya — 
   ek final review pass do specifically isi cheez ke liye aur jahan bhi risk 
   dikhe wahan comment/flag daal do

Is stage ka deliverable: Ek single runnable notebook, README.md, aur final 
performance summary — submission-ready.