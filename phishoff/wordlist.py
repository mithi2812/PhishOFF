"""Compact English/web word list + dictionary-coverage feature (readability of a label)."""
from __future__ import annotations
from functools import lru_cache

WORDS = set("""
able about above account act action active add after again age agency air all alpha alt always america
and angel animal app apple april area art ask auto avenue baby back bake bank bar base bay beach bear beauty
bed bee beer bell best bet better big bike bill bio bird bit black blog blue board boat body bold bone book
boost boot boss box boy brain brand bread bridge bright brown build bus business buy cab cafe cake call camp
car card care cart case cash cast cat center central chair change chat check chef chess chip city class clean
clear click clinic clock cloud club coach code coffee coin cold color com come cook cool copy core corner
cost couch craft cream credit crew crown cup cut cyber daily dance dark dash data date day deal deep delta
design desk dev diamond diet digital direct dish doc dog dollar door dot down dream drive drop dry duck
eagle early earth east easy eat edge edu electric elite email end energy engine epic event ever example
expert express eye fabric face fair family fan farm fashion fast fat fire first fish fit fix flag flash
flat fleet flight floor flow flower fly focus food foot force forest form forum fox frame free fresh
friend front fruit fun fund future gain galaxy game garage garden gas gate gear gem general gift girl
give glass global go goal gold golf good grand graph gray great green grid ground group grow guide gym
hair half hall hand happy hard harbor hat head health heart heat help hero high hill hire history hive
hobby hold home honey hope horse host hot hotel hour house hub human hunt ice idea image in info ink
inn inside iron island jam jet job join joy juice jump just key kid king kit kitchen kiwi knight lab
lake land lane laser late law lead leaf learn legal lemon level life lift light lime line link lion list
little live loan local lock logic long look loop lord love low lucky lunch mail main make map maple
market mart mass master match max media meet mega melon menu metal micro mile milk mind mini mint mirror
mobile model money moon more motion motor mount mouse move movie music name nano nation native nature
navy neo net network new news next nice night noble north nova now number nut oak ocean office oil old
olive one online open orange order origin outdoor over pack page paint palm paper park part party pass
path pay peak pen people pet phone photo pick pilot pine pink pixel pizza place plan plant plate play
plus point polar pool pop port post power press price pride prime print pro pure quick radio rain range
rapid rate raw ray read real red rent rest rich ride right ring rise river road rock room root rose
round route royal run safe sage sail sale salt sand save school science scout sea search secure seed
sell sense serve service shade shape share sharp shell shield shift ship shirt shoe shop shore show side
sign silver simple site sky sleep slow smart smile snap snow social soft solar solid solution sound
source south space spark speed spice sport spot spring square star start state station steam steel
step stock stone stop store storm story stream street strong studio style sugar summer sun super sure
surf swift table tag take talk tank target taste tax tea team tech temple tennis test text thing think
thunder tide tiger time tiny tip toast today tool top total touch tour tower town toy track trade trail
train travel tree trend trip true trust tube turn twin ultra union unit up urban user valley value van
vault vector velvet venture vibe video view villa vine vision voice wall want warm watch water wave way
web week west wheel white wide wild win wind window wine wing wire wise wish wolf wood word work world
worth write yard year yellow yoga young zen zero zone zoo
""".split())


@lru_cache(maxsize=65536)
def coverage(label: str) -> float:
    """Fraction of characters in `label` covered by an optimal segmentation into dictionary words
    (>=3 letters). 1.0 = fully readable (e.g. 'bluecoffee'); ~0 = random (e.g. 'xjkqpzvb')."""
    s = "".join(c for c in label if c.isalpha())
    n = len(s)
    if n == 0:
        return 0.0
    best = [0] * (n + 1)  # best[i] = max chars covered in s[:i]
    for i in range(1, n + 1):
        best[i] = best[i - 1]
        for j in range(max(0, i - 12), i - 2):
            if s[j:i] in WORDS:
                best[i] = max(best[i], best[j] + (i - j))
    return best[n] / n
