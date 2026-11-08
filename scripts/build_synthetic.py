"""Build reproducible, fictitious materials validated against the PDM snapshot.

Six items per class are written. Ordinals seven and eight are held out from the
base and exposed through build_item for new-item evaluation cases. Their values
are deliberately authored; no real product specifications are claimed.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from cadastro_rag.pdm import (applicable, format_description, get_class, identity_key,
                 load_catalog, normalized_attributes, pdm_documents,
                 resolve_ncm, validate_item)


def _at(values, i):
    return values[i % len(values)]


def _attrs(keys: str, values) -> dict:
    return dict(zip(keys.split("|"), values))


def specifications(pid: str, ordinal: int) -> tuple[str | None, dict]:
    if not 1 <= ordinal <= 8:
        raise ValueError("Ordinais suportados: 1 a 8; a base publicada usa 1 a 6.")
    i = ordinal - 1
    name = None
    if pid == "PDM001":
        rows = [
            ("METRICA GROSSA", "M12", "50MM", "8.8", "ACO CARBONO", "ZINCADO BRANCO", "DIN 933"),
            ("METRICA GROSSA", "M16", "70MM", "8.8", "ACO CARBONO", "ZINCADO BRANCO", "DIN 933"),
            ("METRICA FINA", "M10X1,25", "40MM", "10.9", "ACO CARBONO", "OXIDADO PRETO", "DIN 931"),
            ("UNC", "1/2POL", "2POL", "SAE GRAU 5", "ACO CARBONO", "ZINCADO AMARELO", "ASME B18.2.1"),
            ("METRICA GROSSA", "M20", "80MM", "A2-70", "ACO INOX 304", "NATURAL", "DIN 933"),
            ("METRICA GROSSA", "M24", "90MM", "A4-70", "ACO INOX 316", "NATURAL", "DIN 933"),
            ("METRICA GROSSA", "M18", "60MM", "8.8", "ACO CARBONO", "ZINCADO BRANCO", "DIN 933"),
            ("UNF", "3/4POL", "3POL", "SAE GRAU 8", "ACO CARBONO", "ZINCADO AMARELO", "ASME B18.2.1"),
        ]
        attrs = _attrs("ROSCA|BITOLA|COMPRIMENTO|CLASSE RESISTENCIA|MATERIAL|ACABAMENTO|NORMA", rows[i])
    elif pid == "PDM002":
        stainless = i in {4, 5, 7}
        grade = "A4-70" if i == 5 else "A2-70" if stainless else "12.9"
        attrs = {"TIPO CABECA": _at(["CILINDRICA", "CILINDRICA", "ABAULADA", "ESCAREADA"], i),
                 "BITOLA": _at(["M6", "M8", "M10", "M12", "M14", "M16", "M20", "M5"], i),
                 "COMPRIMENTO": f"{[20,25,30,40,50,60,80,16][i]}MM", "CLASSE RESISTENCIA": grade,
                 "MATERIAL": "ACO INOX 316" if i == 5 else "ACO INOX 304" if stainless else "ACO LIGA",
                 "ACABAMENTO": "NATURAL" if stainless else "OXIDADO PRETO"}
    elif pid == "PDM003":
        attrs = {"TIPO": _at(["SEXTAVADA", "SEXTAVADA FLANGEADA", "AUTOTRAVANTE", "CASTELO"], i),
                 "ROSCA": "METRICA GROSSA", "BITOLA": _at(["M6","M8","M10","M12","M16","M20","M24","M30"], i),
                 "CLASSE RESISTENCIA": "8", "MATERIAL": "ACO CARBONO", "ACABAMENTO": "ZINCADO BRANCO",
                 "NORMA": _at(["DIN 934", "DIN 6923", "DIN 985", "DIN 935"], i)}
    elif pid in {"PDM004", "PDM005"}:
        attrs = {"PARA PARAFUSO": _at(["M6","M8","M10","M12","M16","M20","M24","M30"], i),
                 "MATERIAL": "ACO CARBONO" if pid == "PDM004" else "ACO MOLA",
                 "ACABAMENTO": "ZINCADO BRANCO", "NORMA": "DIN 125" if pid == "PDM004" else "DIN 127"}
    elif pid == "PDM006":
        attrs = {"BITOLA": _at(["M6","M8","M10","M12","M16","M20","M24","M12"], i),
                 "COMPRIMENTO": "2M" if i == 7 else "1M", "CLASSE RESISTENCIA": "8.8",
                 "MATERIAL": "ACO CARBONO", "ACABAMENTO": "ZINCADO BRANCO", "NORMA": "DIN 975"}
    elif pid == "PDM010":
        attrs = {"NORMA": "SAE 100R2AT", "DIAMETRO INTERNO": _at(["1/4POL","3/8POL","1/2POL","5/8POL","3/4POL","1POL","1.1/4POL","1.1/2POL"], i),
                 "PRESSAO TRABALHO": f"{[400,330,275,250,215,165,125,90][i]}BAR", "REFORCO": "2 TRAMAS ACO",
                 "MATERIAL COBERTURA": "BORRACHA SINTETICA"}
    elif pid == "PDM011":
        attrs = {"NORMA": "SAE 100R2AT", "DIAMETRO INTERNO": "1/2POL", "PRESSAO TRABALHO": "275BAR",
                 "COMPRIMENTO": f"{[1000,1500,2000,2500,3000,4000,4500,5000][i]}MM",
                 "TERMINAL A": _at(["FEMEA RETA JIC", "MACHO RETO NPT", "FEMEA RETA BSP", "FEMEA RETA ORFS"], i),
                 "TERMINAL B": _at(["FEMEA CURVA 90 GRAUS JIC", "MACHO RETO NPT", "FEMEA RETA BSP", "FEMEA CURVA 90 GRAUS ORFS"], i),
                 "MATERIAL TERMINAIS": "ACO CARBONO ZINCADO"}
    elif pid == "PDM012":
        rows = [
            ("AGUA","EPDM","1POL","10BAR","LONAS TEXTEIS"),
            ("VAPOR","EPDM","3/4POL","12BAR","LONAS TEXTEIS"),
            ("COMBUSTIVEL","NBR","1/2POL","10BAR","LONAS TEXTEIS"),
            ("AGUA","PVC","1.1/2POL","6BAR","LONAS TEXTEIS"),
            ("OLEO","NBR","2POL","10BAR","ESPIRAL ACO + LONAS TEXTEIS"),
            ("AR COMPRIMIDO","SBR","3/8POL","20BAR","LONAS TEXTEIS"),
            ("AGUA","EPDM","3POL","10BAR","ESPIRAL ACO + LONAS TEXTEIS"),
            ("MULTIUSO","PVC","1POL","8BAR","LONAS TEXTEIS"),
        ]
        attrs = _attrs("APLICACAO|MATERIAL|DIAMETRO INTERNO|PRESSAO TRABALHO|REFORCO", rows[i])
    elif pid == "PDM013":
        external = [6,8,10,12,14,16,4,18][i]
        attrs = {"MATERIAL": "POLIURETANO", "DIAMETRO EXTERNO": f"{external}MM",
                 "DIAMETRO INTERNO": f"{external-2}MM", "PRESSAO TRABALHO": "10BAR",
                 "COR": _at(["AZUL","PRETA","CRISTAL","VERMELHA"], i)}
    elif pid == "PDM014":
        attrs = {"APLICACAO": _at(["SUCCAO", "DESCARGA", "SUCCAO E DESCARGA"], i),
                 "MATERIAL": _at(["BORRACHA COM ESPIRAL ACO", "PVC COM ESPIRAL ACO", "PVC COM ESPIRAL PVC RIGIDO"], i),
                 "DIAMETRO INTERNO": _at(["2POL","3POL","4POL","5POL","6POL","8POL","1.1/2POL","10POL"], i),
                 "PRESSAO TRABALHO": "6BAR"}
    elif pid == "PDM020":
        seal, suffix = _at([("BORRACHA AMBOS LADOS","2RS"),("METALICA AMBOS LADOS","ZZ"),("ABERTO","")], i)
        clearance = "C3" if i % 2 == 0 else "NORMAL"
        reference = str(6204 + i) + ("-" + suffix if suffix else "") + ("/C3" if clearance == "C3" else "")
        attrs = {"REFERENCIA": reference, "VEDACAO": seal, "FOLGA": clearance}
    elif pid == "PDM021":
        conical = i % 2 == 0
        clearance = "C3" if i % 3 == 0 else "NORMAL"
        attrs = {"REFERENCIA": f"222{12 + 2*i:02d}E" + ("K" if conical else "") + ("/C3" if clearance == "C3" else ""),
                 "FURO": "CONICO" if conical else "CILINDRICO", "FOLGA": clearance}
    elif pid == "PDM022":
        attrs = {"REFERENCIA": str(30203+i)}
    elif pid == "PDM023":
        attrs = {"TIPO": "PEDESTAL COM ROLAMENTO", "REFERENCIA": f"UCP{204+i}",
                 "DIAMETRO EIXO": f"{20+i*5}MM", "MATERIAL CAIXA": "FERRO FUNDIDO"}
    elif pid == "PDM030":
        rows = [("B","B54","1440MM"),("A","A42","1130MM"),("SPB","SPB 2000","2022MM"),
                ("SPA","SPA 1250","1263MM"),("SPZ","SPZ 1000","1013MM"),("C","C80","2107MM"),
                ("5V","5V750","1905MM"),("B DENTADA","BX60","1594MM")]
        attrs = _attrs("PERFIL|REFERENCIA|COMPRIMENTO EXTERNO", rows[i])
    elif pid == "PDM031":
        attrs = {"DIAMETRO INTERNO": f"{[10,12,15,20,25,30,40,50][i]}MM",
                 "SECAO": _at(["2MM","2,5MM","3MM","3,5MM"], i),
                 "MATERIAL": _at(["NBR","EPDM","FKM (VITON)","SILICONE"], i),
                 "DUREZA": "70 SHORE A" if i % 2 == 0 else "90 SHORE A"}
    elif pid == "PDM032":
        shaft = 25 + i*5
        attrs = {"DIAMETRO EIXO": f"{shaft}MM", "DIAMETRO ALOJAMENTO": f"{shaft+20}MM",
                 "LARGURA": _at(["7MM","8MM","10MM"], i), "TIPO": _at(["BA","BASL","BAB","B1"], i),
                 "MATERIAL": "NBR" if i % 2 == 0 else "FKM (VITON)"}
    elif pid in {"PDM033", "PDM034"}:
        attrs = {"DIAMETRO NOMINAL": _at(["1POL","1.1/4POL","1.1/2POL","2POL","2.1/2POL","3POL","4POL","6POL"], i),
                 "CLASSE PRESSAO": "150#" if i % 2 == 0 else "300#"}
        if pid == "PDM033":
            attrs.update({"MATERIAL FITA": "ACO INOX 316", "ENCHIMENTO": "GRAFITE FLEXIVEL",
                          "ANEL INTERNO": "COM ANEL INTERNO", "NORMA": "ASME B16.20"})
        else:
            attrs.update({"MATERIAL": _at(["EPDM","NBR","PTFE EXPANDIDO"], i), "ESPESSURA": "3MM", "TIPO FACE": "RF"})
    elif pid in {"PDM040", "PDM041", "PDM042", "PDM043"}:
        attrs = {"DIAMETRO NOMINAL": _at(["3/4POL","1POL","1.1/4POL","1.1/2POL","2POL","3POL","4POL","6POL"], i),
                 "CLASSE PRESSAO": "150#", "MATERIAL CORPO": "ACO CARBONO FUNDIDO A216 WCB", "CONEXAO": "FLANGE RF"}
        if pid == "PDM040":
            attrs.update({"PASSAGEM": "PLENA", "VEDACAO SEDE": "PTFE", "ACIONAMENTO": "ALAVANCA"})
        elif pid == "PDM041":
            attrs.update({"CASTELO": "APARAFUSADO", "ACIONAMENTO": "VOLANTE"})
        elif pid == "PDM042":
            attrs["ACIONAMENTO"] = "VOLANTE"
        else:
            attrs["TIPO"] = "PORTINHOLA"
    elif pid == "PDM044":
        attrs = {"DIAMETRO NOMINAL": _at(["2POL","2.1/2POL","3POL","4POL","6POL","8POL","10POL","12POL"], i),
                 "TIPO CORPO": "WAFER", "MATERIAL CORPO": "FERRO FUNDIDO NODULAR",
                 "MATERIAL DISCO": "ACO INOX FUNDIDO A351 CF8M", "VEDACAO SEDE": "EPDM",
                 "ACIONAMENTO": "ALAVANCA" if i < 4 else "REDUTOR"}
    elif pid == "PDM050":
        rows = [
            ("FLANGE", {"TIPO":"PESCOCO WN","DIAMETRO NOMINAL":"2POL","CLASSE PRESSAO":"150#","FACE":"RF","MATERIAL":"ACO CARBONO FORJADO A105","NORMA":"ASME B16.5"}),
            ("TE REDUCAO", {"DIAMETRO NOMINAL":"2POL","DIAMETRO REDUZIDO":"1POL","CLASSE PRESSAO":"3000#","MATERIAL":"ACO CARBONO FORJADO A105","CONEXAO":"ROSCA NPT","NORMA":"ASME B16.11"}),
            ("LUVA REDUCAO", {"DIAMETRO NOMINAL":"1POL","DIAMETRO REDUZIDO":"1/2POL","CLASSE PRESSAO":"3000#","MATERIAL":"ACO INOX FORJADO A182 F316","CONEXAO":"SOLDA ENCAIXE SW","NORMA":"ASME B16.11"}),
            ("BUCHA REDUCAO", {"DIAMETRO NOMINAL":"1.1/2POL","DIAMETRO REDUZIDO":"3/4POL","CLASSE PRESSAO":"150#","MATERIAL":"FERRO MALEAVEL GALVANIZADO","CONEXAO":"ROSCA BSP","NORMA":"NBR 6943"}),
            ("COTOVELO 90 GRAUS", {"DIAMETRO NOMINAL":"4POL","SCHEDULE":"SCH 40","MATERIAL":"ACO CARBONO A234 WPB","CONEXAO":"SOLDA TOPO BW","NORMA":"ASME B16.9"}),
            ("TE", {"DIAMETRO NOMINAL":"3POL","SCHEDULE":"SCH 40S","MATERIAL":"ACO INOX A403 WP316","CONEXAO":"SOLDA TOPO BW","NORMA":"ASME B16.9"}),
            ("LUVA", {"DIAMETRO NOMINAL":"2POL","CLASSE PRESSAO":"3000#","MATERIAL":"ACO CARBONO FORJADO A105","CONEXAO":"ROSCA NPT","NORMA":"ASME B16.11"}),
            ("FLANGE", {"TIPO":"CEGO","DIAMETRO NOMINAL":"4POL","CLASSE PRESSAO":"300#","FACE":"RF","MATERIAL":"ACO INOX FORJADO A182 F316","NORMA":"ASME B16.5"}),
        ]
        name, attrs = rows[i]
        attrs = dict(attrs)
    elif pid == "PDM051":
        rows = [
            ("2POL","SCH 40","ACO CARBONO A106 GR B","SEM COSTURA","CHANFRADAS"),
            ("10POL","SCH 80","ACO CARBONO A106 GR B","SEM COSTURA","CHANFRADAS"),
            ("4POL","SCH 40","ACO CARBONO API 5L GR B","SEM COSTURA","CHANFRADAS"),
            ("1POL","CLASSE MEDIA","ACO GALVANIZADO NBR 5580","COM COSTURA","ROSCADAS"),
            ("2POL","SCH 40S","ACO INOX A312 TP316L","COM COSTURA","LISAS"),
            ("12POL","SCH 40","ACO CARBONO A106 GR B","SEM COSTURA","CHANFRADAS"),
            ("6POL","SCH 160","ACO CARBONO A106 GR B","SEM COSTURA","CHANFRADAS"),
            ("4POL","SCH 10S","ACO INOX A312 TP316L","COM COSTURA","CHANFRADAS"),
        ]
        attrs = _attrs("DIAMETRO NOMINAL|SCHEDULE|MATERIAL|COSTURA|EXTREMIDADES", rows[i])
    elif pid == "PDM060":
        rows = [
            ("FLEXIVEL","2,5MM2","1","450/750V","PVC","PRETO"),
            ("PP","2,5MM2","3","450/750V","PVC",None),
            ("MULTIPOLAR BLINDADO","1,5MM2","4","300V","PVC",None),
            ("RIGIDO","10MM2","1","450/750V","PVC","AZUL"),
            ("FLEXIVEL","6MM2","1","0,6/1KV","HEPR","VERDE/AMARELO"),
            ("PP","4MM2","4","0,6/1KV","XLPE",None),
            ("FLEXIVEL","16MM2","1","450/750V","PVC","VERMELHO"),
            ("MULTIPOLAR BLINDADO","2,5MM2","6","300V","PVC",None),
        ]
        attrs = {k:v for k,v in _attrs("TIPO|SECAO|NUMERO CONDUTORES|TENSAO ISOLAMENTO|ISOLACAO|COR", rows[i]).items() if v is not None}
    elif pid == "PDM061":
        rows = [("COMPRESSAO OLHAL","16MM2","M8"),("PRE-ISOLADO OLHAL","2,5MM2","M4"),
                ("PRE-ISOLADO FORQUILHA","1,5MM2","M3"),("PRE-ISOLADO PINO","1,5MM2",None),
                ("TUBULAR ILHOS","2,5MM2",None),("COMPRESSAO OLHAL","35MM2","M10"),
                ("PRE-ISOLADO OLHAL","4MM2","M6"),("PRE-ISOLADO PINO","6MM2",None)]
        attrs = {k:v for k,v in _attrs("TIPO|SECAO CABO|FURO", rows[i]).items() if v is not None}
        attrs["MATERIAL"] = "COBRE ESTANHADO"
    elif pid == "PDM062":
        rows = [
            {"TIPO":"MINIDISJUNTOR DIN","POLOS":"1P","CORRENTE NOMINAL":"16A","CURVA":"C","CAPACIDADE INTERRUPCAO":"6KA"},
            {"TIPO":"CAIXA MOLDADA","POLOS":"3P","CORRENTE NOMINAL":"100A","CAPACIDADE INTERRUPCAO":"25KA"},
            {"TIPO":"MOTOR","POLOS":"3P","FAIXA AJUSTE":"6-10A"},
            {"TIPO":"MINIDISJUNTOR DIN","POLOS":"2P","CORRENTE NOMINAL":"32A","CURVA":"B","CAPACIDADE INTERRUPCAO":"10KA"},
            {"TIPO":"MOTOR","POLOS":"3P","FAIXA AJUSTE":"9-14A"},
            {"TIPO":"CAIXA MOLDADA","POLOS":"3P","CORRENTE NOMINAL":"250A","CAPACIDADE INTERRUPCAO":"36KA"},
            {"TIPO":"MINIDISJUNTOR DIN","POLOS":"3P","CORRENTE NOMINAL":"63A","CURVA":"C","CAPACIDADE INTERRUPCAO":"10KA"},
            {"TIPO":"MOTOR","POLOS":"3P","FAIXA AJUSTE":"17-23A"},
        ]
        attrs = dict(rows[i])
    elif pid == "PDM063":
        attrs = {"CORRENTE AC3": f"{[9,12,18,25,32,40,50,65][i]}A",
                 "TENSAO BOBINA": _at(["220VCA","110VCA","24VCC","380VCA"], i),
                 "CONTATOS AUXILIARES": _at(["1NA","1NA+1NF","1NF","2NA+2NF"], i)}
    elif pid == "PDM064":
        rows = [("NH","NH00","25A","GL/GG"),("NH","NH0","63A","GL/GG"),
                ("CARTUCHO","10X38MM","16A","GL/GG"),("DIAZED","D II","25A","GL/GG"),
                ("ULTRARRAPIDO NH","NH1","160A","AR"),("NH","NH2","250A","GL/GG"),
                ("NH","NH3","400A","GL/GG"),("CARTUCHO","14X51MM","10A","GL/GG")]
        attrs = _attrs("TIPO|TAMANHO|CORRENTE NOMINAL|CLASSE", rows[i])
    elif pid == "PDM065":
        rows = [("BULBO","9W","BIVOLT","E27","6500K"),("BULBO","12W","BIVOLT","E27","4000K"),
                ("TUBULAR T8","18W","BIVOLT","G13","6500K"),("TUBULAR T8","36W","220V","G13","4000K"),
                ("BULBO","40W","220V","E40","5000K"),("BULBO","15W","BIVOLT","E27","3000K"),
                ("BULBO","20W","BIVOLT","E27","6500K"),("TUBULAR T8","9W","BIVOLT","G13","4000K")]
        attrs = _attrs("TIPO|POTENCIA|TENSAO|BASE|TEMPERATURA COR", rows[i])
    elif pid == "PDM066":
        attrs = {"ROSCA CORPO": _at(["M8","M12","M18","M30"], i),
                 "DISTANCIA SENSORA": f"{[1,2,5,10,2,4,8,15][i]}MM",
                 "MONTAGEM": "FACEADO" if i < 4 else "NAO FACEADO", "SAIDA": _at(["PNP NA","NPN NA","PNP NF"], i),
                 "TENSAO": "10-30VCC", "CONEXAO": _at(["CABO 2M","CONECTOR M12","CABO 5M"], i)}
    elif pid == "PDM067":
        attrs = {"DIAMETRO VISOR": _at(["63MM","100MM","160MM"], i),
                 "FAIXA": f"0-{[6,10,16,25,40,60,100,160][i]}BAR",
                 "CONEXAO": "1/4POL NPT INFERIOR" if i < 3 else "1/2POL NPT INFERIOR",
                 "MATERIAL CAIXA": "ACO INOX 304", "ENCHIMENTO": "GLICERINA"}
    elif pid == "PDM070":
        material = _at(["VAQUETA","RASPA","NITRILICA","LATEX","MALHA REVESTIDA PU","VAQUETA","RASPA","NITRILICA"], i)
        attrs = {"MATERIAL": material, "TAMANHO": _at(["G","M","9","8","10","P","11","7"], i), "CA": str(41000 + ordinal)}
        if material in {"VAQUETA","RASPA"}:
            attrs["CANO"] = _at(["CURTO","LONGO 20CM","LONGO 30CM"], i)
    elif pid == "PDM071":
        attrs = {"TIPO": _at(["BOTINA CADARCO","BOTINA ELASTICO","BOTA CANO LONGO"], i),
                 "TAMANHO": str(38+i), "BIQUEIRA": "ACO" if i%2 == 0 else "COMPOSITE",
                 "SOLADO": _at(["PU BIDENSIDADE","PU MONODENSIDADE","NBR"], i), "COR": "PRETA", "CA": str(42000+ordinal)}
    elif pid == "PDM072":
        attrs = {"LENTE": _at(["INCOLOR","CINZA","AMBAR","ESPELHADA"], i),
                 "TRATAMENTO": _at(["ANTIRRISCO","ANTIEMBACANTE","ANTIEMBACANTE E ANTIRRISCO"], i),
                 "TIPO": "LENTE UNICA", "CA": str(43000+ordinal)}
    elif pid == "PDM080":
        attrs = {"CLASSIFICACAO AWS": _at(["E6010","E6013","E7018","E308L-16","E316L-16","E7018-1","ENICRFE-3","E6013"], i),
                 "DIAMETRO": _at(["3,25MM","2,5MM","3,25MM","2,5MM","3,25MM","4MM","3,25MM","4MM"], i)}
    elif pid == "PDM081":
        rows = [("CORTE","115MM","1MM",None),("DESBASTE","115MM","6,4MM",None),("FLAP","115MM",None,"60"),
                ("CORTE","180MM","1,6MM",None),("DESBASTE","230MM","6,4MM",None),("FLAP","125MM",None,"80"),
                ("FLAP","180MM",None,"40"),("CORTE","230MM","2MM",None)]
        attrs = {k:v for k,v in _attrs("TIPO|DIAMETRO|ESPESSURA|GRAO", rows[i]).items() if v is not None}
        attrs.update({"APLICACAO":"ACO CARBONO E INOX", "FURO":"22,23MM"})
    elif pid == "PDM082":
        attrs = {"TIPO": "HSS" if i<4 else "HSS COBALTO" if i<6 else "METAL DURO",
                 "DIAMETRO": f"{[3,4,5,6,8,10,12,16][i]}MM", "HASTE":"CILINDRICA", "NORMA":"DIN 338"}
    elif pid == "PDM090":
        rows = [("HIDRAULICO","ISO VG 46","BALDE 20L"),("COMPRESSOR","ISO VG 68","BALDE 20L"),
                ("ENGRENAGEM","ISO VG 220","TAMBOR 200L"),("MOTOR DIESEL","SAE 15W40","FRASCO 1L"),
                ("TURBINA","ISO VG 32","TAMBOR 200L"),("ENGRENAGEM","ISO VG 460","BALDE 20L"),
                ("HIDRAULICO","ISO VG 100","CONTAINER 1000L"),("MOTOR DIESEL","SAE 10W30","BALDE 20L")]
        attrs = _attrs("APLICACAO|VISCOSIDADE|EMBALAGEM", rows[i])
    elif pid == "PDM100":
        name = "FILTRO " + _at(["AR","OLEO LUBRIFICANTE","COMBUSTIVEL","HIDRAULICO","SEPARADOR AR/OLEO","AR","HIDRAULICO","COMBUSTIVEL"], i)
        manufacturer = _at(["DONALDSON","MANN","FLEETGUARD","HYDAC","PARKER","BALDWIN","FRAM","TECFIL"], i)
        application = "UNIDADE HIDRAULICA" if "HIDRAULICO" in name else "COMPRESSOR" if "SEPARADOR" in name else "MOTOR DIESEL"
        attrs = {"APLICACAO":application,"FABRICANTE":manufacturer,"REFERENCIA FABRICANTE":f"SYN-PDM100-{ordinal:02d}"}
    elif pid == "PDM110":
        rows = [("BUCHA EXCENTRICO","BRITADOR CONICO","RAPTOR 450","FLSMIDTH","BRONZE TM23"),
                ("ROTOR","BOMBA CENTRIFUGA","ETANORM 65-200","KSB","FERRO FUNDIDO"),
                ("PASTILHA FREIO","CAMINHAO FORA DE ESTRADA","777G","CATERPILLAR",None),
                ("DISCO FREIO","CAMINHAO FORA DE ESTRADA","793F","CATERPILLAR","FERRO FUNDIDO"),
                ("ENGRENAGEM","REDUTOR","B3SH 11","FLENDER","ACO LIGA"),
                ("TELA","PENEIRA VIBRATORIA","F-CLASS 2.4X6.1","HAVER","POLIURETANO"),
                ("REVESTIMENTO","MOINHO BOLAS","MB 4.2X6.8","METSO","ACO MANGANES"),
                ("ROLETE CARGA","CORREIA TRANSPORTADORA","TC-01","FLEXCO","ACO CARBONO SAE 1045")]
        name, app, model, manufacturer, material = rows[i]
        attrs = {"APLICACAO":app,"MODELO EQUIPAMENTO":model,"FABRICANTE":manufacturer,
                 "REFERENCIA FABRICANTE":f"SYN-PDM110-{ordinal:02d}"}
        if material:
            attrs["MATERIAL"] = material
    else:
        raise KeyError(pid)
    return name, attrs


def build_item(catalog: dict, id_pdm: str, ordinal: int) -> dict:
    c = get_class(catalog, id_pdm)
    name, attrs = specifications(id_pdm, ordinal)
    if id_pdm == "PDM100":
        noun, qualifier = "FILTRO", name.removeprefix("FILTRO ")
    elif id_pdm in {"PDM050", "PDM110"}:
        noun, qualifier = name, ""
    else:
        noun, qualifier = c["substantivo"], c["qualificador"]
    attrs = normalized_attributes(c, attrs)
    validation = validate_item(c, attrs, noun, qualifier)
    if not validation["valid"]:
        raise ValueError(f"{id_pdm}/{ordinal} invalido: {validation}")
    ncm = resolve_ncm(c, attrs, noun, qualifier)
    if ncm is None:
        raise ValueError(f"{id_pdm}/{ordinal}: NCM nao resolvido pelo snapshot")
    centers = {1:["1100","1200"],2:["1300"],3:["1100","1200"],4:["1300"],5:["9000"],6:["2100"]}.get(ordinal,["1100"])
    return {
        "codigo_material":f"SYN-{id_pdm}-{ordinal:02d}", "id_pdm":id_pdm,
        "substantivo":noun, "qualificador":qualifier, "atributos":attrs,
        "descricao_padronizada":format_description(c,attrs,noun,qualifier),
        "unidade_medida":c["unidade_padrao"], "ncm":ncm, "grupo_mercadoria":c["grupo_mercadoria"],
        "fabricante":attrs.get("FABRICANTE"), "referencia_fabricante":attrs.get("REFERENCIA FABRICANTE"),
        "centros":centers, "status":"BLOQUEADO" if ordinal==5 else "OBSOLETO" if ordinal==6 else "ATIVO",
        "substituto_codigo":None, "sintetico":True,
    }


def _write_jsonl(path: Path, rows: list[dict]):
    with path.open("w",encoding="utf-8",newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")


def main() -> None:
    data = PROJECT / "data"
    data.mkdir(exist_ok=True)
    catalog = load_catalog(data / "pdm_source.json")
    materials = [build_item(catalog,c["id_pdm"],ordinal) for c in catalog["classes"] for ordinal in range(1,7)]
    # Check held-out new materials too, without indexing or writing them as base.
    heldout = [build_item(catalog,c["id_pdm"],ordinal) for c in catalog["classes"] for ordinal in (7,8)]
    keys = []
    for item in materials + heldout:
        c = get_class(catalog,item["id_pdm"])
        key = identity_key(c,item["atributos"],item["substantivo"],item["qualificador"])
        if key is None:
            raise ValueError("Identidade incompleta: "+item["codigo_material"])
        keys.append(key)
    if len(set(keys)) != len(keys):
        raise ValueError("Identidades repetidas na base ou nos ordinais reservados")
    condition_coverage = {}
    for c in catalog["classes"]:
        rows = [r for r in materials if r["id_pdm"] == c["id_pdm"]]
        for rule in c["atributos"]:
            if rule["obrigatorio"] and rule["quando_se_aplica"] != "sempre":
                states = [applicable(c,rule,r["atributos"],r["substantivo"],r["qualificador"]) for r in rows]
                if True not in states or False not in states:
                    raise ValueError(f"Cobertura condicional incompleta: {c['id_pdm']}/{rule['nome']}")
                condition_coverage[c["id_pdm"]+"/"+rule["nome"]] = {"aplica":states.count(True),"nao_aplica":states.count(False)}
    (data / "pdm_catalog.json").write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    _write_jsonl(data / "materials.jsonl",materials)
    _write_jsonl(data / "pdm_documents.jsonl",pdm_documents(catalog))
    fields = list(materials[0])
    with (data / "materials.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for item in materials:
            row = dict(item)
            row["atributos"] = json.dumps(row["atributos"],ensure_ascii=False,sort_keys=True)
            row["centros"] = "|".join(row["centros"])
            writer.writerow(row)
    print(json.dumps({"materiais":len(materials),"classes":len(catalog["classes"]),
                      "status":dict(Counter(r["status"] for r in materials)),
                      "identidades_unicas":len(materials),"novos_reservados_validados":len(heldout),
                      "atributos_condicionais_obrigatorios_cobertos":len(condition_coverage),
                      "cobertura_condicional":condition_coverage,"ncm_scope":catalog["ncm_scope"]},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
