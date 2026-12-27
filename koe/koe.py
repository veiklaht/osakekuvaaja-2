import yfinance as yf, time, json, os, collections
from yfinance import EquityQuery as Q
os.makedirs("koe/ulos",exist_ok=True); out={}
def kaikki(nimi,q,raja=10000):
    r=[];o=0
    while o<raja:
        for k in range(3):
            try: d=yf.screen(q,offset=o,size=250,sortField="intradaymarketcap",sortAsc=False); break
            except Exception as e: print(nimi,o,repr(e)[:150],flush=True); d=None; time.sleep(5)
        if not d or not d.get("quotes"): break
        r+=d["quotes"]; o+=250
        if o>=d.get("total",0): break
        time.sleep(.5)
    out[nimi]=[{k:x.get(k) for k in("symbol","shortName","longName","quoteType","exchange","fullExchangeName","marketCap","currency","financialCurrency","averageDailyVolume3Month","firstTradeDateMilliseconds","market","typeDisp")} for x in r]
    print(nimi,len(r),d and d.get("total"),collections.Counter(x.get("exchange") for x in r).most_common(6),[(x["symbol"],x.get("longName") or x.get("shortName")) for x in r[-4:]],flush=True)
for e,reg in (("HEL","fi"),("STO","se"),("CPH","dk"),("OSL","no")): kaikki(e,Q("and",[Q("eq",["region",reg]),Q("eq",["exchange",e])]))
for nm,exs,reg in (("US",["NMS","NYQ"],"us"),):
    kaikki(nm,Q("and",[Q("eq",["region",reg]),Q("is-in",["exchange",*exs]),Q("gt",["intradaymarketcap",1e10])]),1500)
for e,reg in (("GER","de"),("PAR","fr"),("AMS","nl"),("MIL","it"),("MCE","es"),("LSE","gb"),("EBS","ch")):
    kaikki(e,Q("and",[Q("eq",["region",reg]),Q("eq",["exchange",e]),Q("gt",["intradaymarketcap",5e9])]),500)
json.dump(out,open("koe/ulos/seula.json","w"),ensure_ascii=False)
for f in os.listdir("koe/ulos"):
    if f!="seula.json": os.remove("koe/ulos/"+f)
t=[x["symbol"] for x in out["STO"][:300]]; a=time.time(); ok=0
for i in range(0,300,50):
    d=yf.download(t[i:i+50],period="max",interval="1d",auto_adjust=True,progress=False,threads=4); ok+=int(d["Close"].notna().any().sum())
print("eräkurssit",ok,"/",len(t),round(time.time()-a),"s",flush=True)
a=time.time()
for s in t[:20]: yf.Ticker(s).info
print("info 20 kpl",round(time.time()-a,1),"s")
