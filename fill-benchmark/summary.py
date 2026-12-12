from statistics import median
for case in range(10):
    rows = []
    for side in ['base','new','final']:
        with open(side + '.timing') as f:
            values = [median(list(map(float, s.split()[14:]))) for s in f if int(s.split()[1]) == case]
        assert len(values)==6
        rows.append(median(values))
    a,b,c = rows
    print(case, *(round(x,2) for x in rows), round(100*(c/a-1),2), round(100*(c/b-1),2))
