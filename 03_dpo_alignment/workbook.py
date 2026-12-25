"""Excel 工作簿，保留原始回答并禁用模型文本的公式解析。"""
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference


def export(groups, path, metrics, low, note, loss_data):
    wb = Workbook()
    wb.remove(wb.active)
    def sheet(title, headers, widths):
        ws = wb.create_sheet(title)
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = "C2"
        ws.append(headers)
        for i, w in enumerate(widths,1):
            ws.column_dimensions[get_column_letter(i)].width = w
        return ws

    meta = sheet("01_实验概览",["实验","集合","题数","底模","Rank","轮数","学习率","β","秒","峰值 MiB","训练起点"],
                 [31,17,10,36,10,10,13,10,12,13,25])
    headers = ["实验","集合","类别","指标","题数","微调前","微调后","变化(百分点)","改善题数","退步题数"]
    overall, cats = [sheet(name,headers,[31,17,19,24,9,13,13,17,13,13]) for name in ("02_整体评分","03_分类评分")]
    details = {tag:sheet(title, ["实验","集合","序号","组号","类别","诊断","问题","偏好回答","非偏好回答","微调前","微调后"]+
                         [v[0]+" 前→后" for v in metrics.values()], [30,15,8,23,16,25,43,30,30,38,38]+[21]*len(metrics))
               for tag,title in [("", "04_逐题对比"), ("改善","05_改善样本"),("退步","06_退步样本"),
                                 ("格式错误","07_格式错误"),("需核查新百分数","08_数字复核")]}
    losses = sheet("09_训练损失", ["实验","步数","轮次","Loss","10 步移动均值","轮均值"], [32,12,12,16,20,16])
    rules = sheet("10_指标说明",["指标","字段","方向","判定规则"],[26,28,12,92])
    rules.append(["统计范围","全部题目","",note])
    for k,(name,desc) in metrics.items():
        rules.append([name,k,"越低越好" if k in low else "越高越好",desc])
    rules.append(["训练损失","Loss","", "每次优化器更新的平均 DPO 损失，移动均值取最近最多 10 步。下降不保证生成质量提高。"])
    seen = set()
    for g in groups:
        run, split, m = g["run"],g["split"],g["meta"]
        meta.append([run,split,g["n"],m["model"],m["rank"],m["epochs"],m["lr"],m.get("beta"),m["seconds"],m["peak_MiB"],
                     "SFT" if m.get("sft") else "指令底模"])
        for cat,c in [("全部",g), *g["categories"].items()]:
            ws = overall if c is g else cats
            rows = g["rows"] if c is g else [r for r in g["rows"] if r["cat"]==cat]
            for key,(name,_) in metrics.items():
                a,b = c["counts"][key]
                n = c["n"]
                change = [(r["y"][key]-r["x"][key])*(-1 if key in low else 1) for r in rows]
                ws.append([run,split,cat,name,n,a/n,b/n,100*(b-a)/n,change.count(1),change.count(-1)])
                for i in (6,7):
                    ws.cell(ws.max_row,i).number_format="0.00%"
                cell = ws.cell(ws.max_row,8)
                cell.number_format = "+0.00;-0.00;0.00"
                if a!=b:
                    cell.fill = PatternFill("solid", fgColor="C5F1DE" if sum(change)>0 else "FFDAD4")
        for i,r in enumerate(g["rows"],1):
            line = [run,split,i,r["id"],r["cat"]," / ".join(r["tags"]),r["prompt"],r["ref"],r["rejected"],r["before"],r["after"]]
            line += [f"{int(r['x'][k])} → {int(r['y'][k])}" for k in metrics]
            for tag,ws in details.items():
                if not tag or tag in r["tags"]:
                    ws.append(line)
                    color = {"改善":"C5F1DE","退步":"FFDAD4","保持命中":"D2E7FA"}.get(r["tags"][0],"FFF0CF")
                    ws.cell(ws.max_row,6).fill=PatternFill("solid",fgColor=color)
        if run not in seen:
            first = losses.max_row+1
            for point in loss_data(m):
                losses.append([run,*point])
            if losses.max_row>=first:
                chart = LineChart()
                chart.title=run
                chart.add_data(Reference(losses,min_col=4,max_col=6,min_row=first,max_row=losses.max_row))
                from openpyxl.chart.series import SeriesLabel
                for series, name in zip(chart.series, ["Loss","移动均值","轮均值"]):
                    series.title = SeriesLabel(v=name)
                chart.set_categories(Reference(losses,min_col=2,min_row=first,max_row=losses.max_row))
                losses.add_chart(chart, "H"+str(2+len(seen)*18))
            seen.add(run)
    for ws in wb:
        ws.auto_filter.ref=ws.dimensions
        for i,row in enumerate(ws.rows,1):
            ws.row_dimensions[i].height = 36 if i==1 else 155 if ws in details.values() else 66 if ws==rules else 28
            for cell in row:
                if isinstance(cell.value,str):
                    cell.data_type="s"
                cell.alignment=Alignment(vertical="center",wrap_text=True)
                cell.font=Font(name="Microsoft YaHei",size=10,bold=i==1,color="FFFFFF" if i==1 else "17374A")
                if i==1 or (i%2==0 and not cell.fill.patternType):
                    cell.fill=PatternFill("solid",fgColor="14364A" if i==1 else "EFF5F8")
    wb.save(path)
