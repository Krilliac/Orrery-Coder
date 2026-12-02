from phase_a import *
if __name__=="__main__":
    waitfile(D/"wide-control-parity.json",180)
    assert read(D/"wide-control-parity.json")["passed"]
    evalset("wide-transfer-control",D/"wide-control")
    tooldev("released-1b",ONE)
    pub=ROOT/"data/foundation-03/release-004"
    waitfile(pub/"READY.json",900)
    assert read(pub/"READY.json")["ready"]
    shards=pub/"shards";n=read(shards/"manifest.json")["token_counts"]["train"]
    target=(min(n,86_000_000)//32768)*32768
    cpt("foundation-small-clean",D/"bridge/export",shards,D/"small-cpt-clean","1b-core",target,1840,853)
    print("SMALL_FOUNDATION_READY",flush=True)
