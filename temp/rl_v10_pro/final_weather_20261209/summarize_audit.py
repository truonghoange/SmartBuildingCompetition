"""Turn completed blind checkpoint evaluations into critical-loss tables."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

from audit_weather import HERE, save


def main():
    source=HERE/"audit_both.json"
    if not source.exists():
        raise RuntimeError("Full paired Holdout/Stress audit is not complete")
    result=json.loads(source.read_text())
    report=["# Audit bản Kaggle 59570854 (0,00916)",
            "", "Chấm trực tiếp mã nhúng trong notebook đã nộp; SHA-256 được khóa trước lượt này. "
            "Đối chứng giữ cùng trọng số ES, chỉ tắt weather. Fresh simulator và checksum occupancy khớp từng cặp.",
            "", "Hold-out ở đây là chấm mù đối với checkpoint đã khóa; các tòa từng được đánh giá trong lịch sử dự án. "
            "Không coi đây là tập chưa ai từng xem. Không dùng Hold-out/Stress để tối ưu hoặc chọn checkpoint mới.", ""]
    critical={}
    paired=[]
    for split,group in result.items():
        weather=group["weather"];base=group["es_only"]
        components=weather["components"]
        report += [f"## {split}: {weather['n']} kịch bản × {weather['steps']} bước", "",
                   f"- Bản 59570854: **{weather['mean_score']:.9f}**.",
                   f"- Cùng ES, tắt weather: {base['mean_score']:.9f}.",
                   f"- Thay đổi điểm: {weather['change_vs_es_only_pct']:+.4f}%; thắng {weather['wins_vs_es_only']}/{weather['n']}.",
                   f"- False-release room-steps: {weather['fp']}; độ lệch nhiệt lớn nhất khi có người: {weather['max_dev_k']:.3f} K.", "",
                   "| Thành phần | Điểm/bước | % tổng điểm |", "|---|---:|---:|"]
        for key,label in (("comfort","Tiện nghi"),("occupied_ec","Năng lượng + carbon khi có người"),("unoccupied_ec","Năng lượng + carbon khi trống")):
            report.append(f"| {label} | {components[key]:.9f} | {100*components[key]/weather['mean_score']:.2f}% |")
        report += ["", f"Nếu tách theo loại phạt: energy chiếm {100*components['energy']/weather['mean_score']:.2f}%, "
                   f"carbon {100*components['carbon']/weather['mean_score']:.2f}%, comfort {100*components['comfort']/weather['mean_score']:.2f}%."]
        bins=defaultdict(lambda:defaultdict(float))
        delta_bins=defaultdict(lambda:defaultdict(float))
        zones=[];devices=defaultdict(float);events=[]
        occupied_steps=defaultdict(int)
        for scenario,score in weather["scores"].items():
            building,case=scenario.split("/")
            row=json.loads((HERE/"audit"/split/building/case/"weather/summary.json").read_text())
            reference=json.loads((HERE/"audit"/split/building/case/"es_only/summary.json").read_text())
            paired.append({"split":split,"scenario":scenario,"steps":weather["steps"],"score":score,
                           "es_only_score":reference["score"],"delta_pct":100*(score/reference["score"]-1),
                           "comfort":row["components_per_step"]["comfort"],"occupied_ec":row["components_per_step"]["occupied_ec"],
                           "unoccupied_ec":row["components_per_step"]["unoccupied_ec"],"fp":row["fp"],"max_dev_k":row["max_dev_k"]})
            for key in ("comfort","occupied_ec","unoccupied_ec"):
                paired[-1][f"delta_{key}"]=row["components_per_step"][key]-reference["components_per_step"][key]
            for dimension,labels in row["bins"].items():
                for label,values in labels.items():
                    for key,value in values.items():
                        bins[f"{dimension}/{label}"][key]+=value/weather["steps"]/weather["n"]
                        delta_bins[f"{dimension}/{label}"][key]+=(value-reference["bins"].get(dimension,{}).get(label,{}).get(key,0))/weather["steps"]/weather["n"]
            events += [dict(event,scenario=scenario) for event in row["worst_steps"]]
            with gzip.open(HERE/"audit"/split/building/case/"weather/steps.csv.gz","rt",encoding="utf-8") as stream:
                for step in csv.DictReader(stream):
                    if float(step["occupancy"])>0:
                        occupied_steps["all"]+=1
                        for threshold in (.5,1,2):
                            occupied_steps[f"over_{threshold}K"]+=int(float(step["max_dev_k"])>threshold)
            for name,values in row["zones"].items():
                zones.append({"scenario":scenario,"zone":name,"comfort_score_contribution":values.get("comfort_loss",0)/weather["steps"]/weather["n"],
                              "max_dev_k":values.get("max_dev_k",0),"false_release_zone_steps":values.get("false_release_zone_steps",0)})
            for key,value in row["device_kwh"].items():devices[key]+=value/weather["n"]
        worst=sorted([r for r in paired if r["split"]==split],key=lambda r:r["score"],reverse=True)
        zones.sort(key=lambda r:r["comfort_score_contribution"],reverse=True)
        false_releases=sorted([z for z in zones if z["false_release_zone_steps"]>0],key=lambda z:z["false_release_zone_steps"],reverse=True)
        critical[split]={"components":components,"energy_carbon_share":(components['occupied_ec']+components['unoccupied_ec'])/weather['mean_score'],
                         "bins":{k:dict(v) for k,v in bins.items()},"top_scenarios":worst[:5],"top_comfort_zones":zones[:10],
                         "mean_device_kwh":dict(devices),"weather_delta_components":{k:components[k]-base["components"][k] for k in components},
                         "weather_delta_bins":{k:dict(v) for k,v in delta_bins.items()},
                         "occupied_steps":dict(occupied_steps),
                         "false_release_zones":false_releases,
                         "critical_comfort_events":sorted(events,key=lambda e:e["comfort"],reverse=True)[:10]}
        report += ["", "### Weather thay đổi thành phần nào?", "", "Delta dưới đây = bật weather − tắt weather; số âm là giảm loss.",
                   "", "| Thành phần | Delta điểm/bước |", "|---|---:|"]
        for key in ("comfort","occupied_ec","unoccupied_ec"):
            report.append(f"| {key} | {components[key]-base['components'][key]:+.9f} |")
        dc=components["comfort"]-base["components"]["comfort"]
        dec=(components["energy"]+components["carbon"])-(base["components"]["energy"]+base["components"]["carbon"])
        if dc>0 and dec<0:
            report += ["", ("Weather tiết kiệm E+C nhưng phần tiện nghi tăng lớn hơn phần tiết kiệm, nên tổng loss xấu nhẹ."
                            if dc+dec>0 else "Weather tiết kiệm E+C nhiều hơn phần phạt tiện nghi tăng thêm, nên tổng loss tốt nhẹ.")]
        morning=bins.get("phase/occupied_morning",{}).get("comfort",0)
        preopen=bins.get("phase/unoccupied_preopen",{}).get("unoccupied_ec",0)
        report += ["", f"**Ưu tiên autopsy:** {100*morning/max(components['comfort'],1e-30):.2f}% phạt tiện nghi nằm ở buổi sáng; "
                   f"E+C trước giờ mở cửa chiếm {100*preopen/weather['mean_score']:.2f}% tổng loss. "
                   "Tối ưu AHU lead/hysteresis cần cân đối chi phí chuẩn bị và tiện nghi lúc mở cửa."]
        report += ["", "### Năm kịch bản mất điểm nhiều nhất", "", "| Kịch bản | Điểm | Tiện nghi | E+C có người | E+C trống |", "|---|---:|---:|---:|---:|"]
        for row in worst[:5]:report.append(f"| {row['scenario']} | {row['score']:.6f} | {row['comfort']:.6f} | {row['occupied_ec']:.6f} | {row['unoccupied_ec']:.6f} |")
        report += ["", "### Giai đoạn mất điểm", "", "| Giai đoạn | Tiện nghi | E+C có người | E+C trống |", "|---|---:|---:|---:|"]
        for key,row in bins.items():
            if key.startswith("phase/"):
                report.append(f"| {key[6:]} | {row['comfort']:.7f} | {row['occupied_ec']:.7f} | {row['unoccupied_ec']:.7f} |")
        report += ["", "### Theo nhiệt độ ngoài trời", "", "| Vùng OAT | Tiện nghi | E+C có người | E+C trống |", "|---|---:|---:|---:|"]
        for key,row in bins.items():
            if key.startswith("weather/"):
                report.append(f"| {key[8:]} | {row['comfort']:.7f} | {row['occupied_ec']:.7f} | {row['unoccupied_ec']:.7f} |")
        report += ["", "### Năng lượng thiết bị trung bình mỗi kịch bản", "", "| Thiết bị | kWh trong toàn horizon |", "|---|---:|"]
        for key,label in (("fan_kwh","Quạt"),("chiller_kwh","Điện làm lạnh"),("gas_kwh","Nhiên liệu sưởi"),("pump_kwh","Bơm")):
            report.append(f"| {label} | {devices[key]:,.2f} |")
        report += ["", "Các kWh này giúp nhận diện tải thiết bị; không phải tỷ trọng điểm vì giá năng lượng và hệ số carbon khác nhau."]
        report += ["", "### Các phòng đóng góp phạt tiện nghi lớn nhất", "", "| Kịch bản / phòng | Đóng góp vào điểm tập | Max lệch K |", "|---|---:|---:|"]
        for row in zones[:5]:report.append(f"| {row['scenario']} / {row['zone']} | {row['comfort_score_contribution']:.8f} | {row['max_dev_k']:.3f} |")
        report += ["", "### Các đợt tiện nghi xấu nhất", "", "| Kịch bản | Thời điểm | Giai đoạn | OAT °C | Max lệch K | Comfort loss tại bước |", "|---|---|---|---:|---:|---:|"]
        for event in critical[split]["critical_comfort_events"][:5]:
            report.append(f"| {event['scenario']} | {event['timestamp']} | {event['phase']} | {event['oat_c']:.1f} | {event['max_dev_k']:.3f} | {event['comfort']:.6f} |")
        report += ["", "Trong các bước có người, số bước có ít nhất một phòng vượt biên tiện nghi: " +
                   "; ".join(f">{threshold} K: {occupied_steps[f'over_{threshold}K']}/{occupied_steps['all']}" for threshold in (.5,1,2))+"."]
        if false_releases:
            report += ["", "### False release theo phòng", "", "| Kịch bản / phòng | Room-steps có người nhưng bị release | Comfort loss của phòng / điểm tập |", "|---|---:|---:|"]
            for zone in false_releases:
                report.append(f"| {zone['scenario']} / {zone['zone']} | {int(zone['false_release_zone_steps'])} | {zone['comfort_score_contribution']:.9f} |")
            report += ["", "Đây là số room-steps, không phải số sự kiện độc lập. Nhiều bước có thể thuộc cùng một đợt release sai. "
                       "Comfort loss ở cột cuối là toàn episode của phòng, không phải tác động nhân quả chỉ do các bước release sai."]
        report += ["", "Đóng góp tiện nghi được tính theo đúng hàm productivity của simulator và kiểm tra cộng khớp reward. "
                   "Đây là phân bổ phạt tiện nghi, không phải ước lượng tác động nhân quả của từng hành động.", ""]
    report += ["## Giả thuyết cho đúng một lượt cloud cuối", "",
        "Weather hiện nhân giảm biên độ hai đầu ra zone-margin của RL, không thay trực tiếp toàn bộ biên tiện nghi. "
        "Actor ES cũ được tối ưu khi chưa áp dụng weather nên điểm vận hành sau khi kết hợp chưa được tối ưu chung.", "",
        "Thử CRN ES chung 388 trọng số head + 3 tham số t_lo, t_hi, factor trên encoder và physics đã khóa. "
        "Bổ sung kịch bản Dev ôn hòa của cả hai tòa. Dùng horizon đủ dài để bao gồm phục hồi sau cuối tuần. "
        "Giữ baseline 0,00916 nếu ứng viên không vượt gate đã đặt trước trên Dev và Val-Full.", "",
        "Mức phạt còn lại không đồng nghĩa toàn bộ là dư địa có thể lấy được. Một phần đến từ tải nhiệt/giới hạn thiết bị. "
        "Phép thử mới chỉ kiểm chứng giả thuyết hiệu chỉnh chung; chưa có bằng chứng tăng điểm Kaggle trước khi chạy/chấm."]
    if (HERE/"loss_autopsy.png").exists():
        report += ["", "## Biểu đồ tổng hợp", "", "![Cơ cấu loss và delta weather](loss_autopsy.png)"]
    save(HERE/"critical_loss.json",critical)
    with (HERE/"paired_scores.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    (HERE/"Critical_Loss_Autopsy.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps({s:{"energy_carbon_share":r["energy_carbon_share"],"worst":r["top_scenarios"][0]} for s,r in critical.items()},indent=2))


if __name__=="__main__":main()
