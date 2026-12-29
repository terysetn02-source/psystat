"""The drawing canvas of the SEM module."""
import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView

from psystat_lib.widgets import _ui_font


class SEMNode(QGraphicsItem):
    def __init__(self, name, is_latent=False):
        super().__init__()
        self.name = name
        self.is_latent = is_latent
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.edges = []
        self.width = 110
        self.height = 65 if not is_latent else 85

    def boundingRect(self):
        return QRectF(-self.width/2, -self.height/2, self.width, self.height)

    def paint(self, painter, option, widget):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        scene = self.scene()
        is_temp = False
        if scene and hasattr(scene, 'views') and scene.views():
            is_temp = getattr(scene.views()[0], 'temp_node', None) == self

        if is_temp: pen = QPen(QColor("#F59E0B"), 4)
        elif self.isSelected(): pen = QPen(QColor("#DC2626"), 3)
        else: pen = QPen(QColor("#2B6CB0") if self.is_latent else QColor("#4A5568"), 2)
            
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor("#EBF8FF") if self.is_latent else QColor("#FFFFFF")))

        if self.is_latent: painter.drawEllipse(self.boundingRect())
        else: painter.drawRoundedRect(self.boundingRect(), 5, 5)

        painter.setPen(QPen(Qt.GlobalColor.black))
        painter.setFont(_ui_font(11, QFont.Weight.Bold))
        painter.drawText(self.boundingRect(), Qt.AlignmentFlag.AlignCenter, self.name)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            for edge in self.edges:
                edge.update_position()
        return super().itemChange(change, value)


class SEMEdge(QGraphicsItem):
    """Directed path (→) or covariance/correlation arc (↔) between two SEM nodes.

    is_covariance=True renders a dashed curved double-headed arrow and generates
    a ~~ line in the Lavaan/semopy syntax. is_covariance=False (default) renders
    a solid directed arrow and generates =~ (measurement) or ~ (structural) lines.
    """
    def __init__(self, source, dest, is_covariance=False):
        super().__init__()
        self.source = source
        self.dest = dest
        self.is_covariance = is_covariance   # True → ~~ (covariance/variance arc)
        self.source.edges.append(self)
        self.dest.edges.append(self)
        self.setZValue(-1)
        self.arrowSize = 12
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)

    def update_position(self):
        self.prepareGeometryChange()

    def boundingRect(self):
        return QRectF(self.source.pos(), self.dest.pos()).normalized().adjusted(-15, -15, 15, 15)

    def paint(self, painter, option, widget):
        if not self.source or not self.dest: return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        line = QLineF(self.source.pos(), self.dest.pos())
        if line.length() == 0: return

        is_sel = self.isSelected()
        pen_color = QColor("#DC2626") if is_sel else (QColor("#0D9488") if self.is_covariance else QColor("#4A5568"))
        pen_width = 3 if is_sel else 2
        pen_style = Qt.PenStyle.DashLine if self.is_covariance else Qt.PenStyle.SolidLine
        painter.setPen(QPen(pen_color, pen_width, pen_style, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))

        if self.is_covariance and self.source != self.dest:
            # Curved arc for covariance: draw a quadratic bezier offset perpendicular
            # to the straight line so it is visually distinct from structural paths.
            mid = QPointF((line.x1() + line.x2()) / 2, (line.y1() + line.y2()) / 2)
            perp_angle = np.arctan2(-line.dy(), line.dx()) + np.pi / 2
            curve_offset = min(line.length() * 0.35, 80)
            ctrl = QPointF(mid.x() + curve_offset * np.cos(perp_angle),
                           mid.y() - curve_offset * np.sin(perp_angle))
            path = QPainterPath(line.p1())
            path.quadTo(ctrl, line.p2())
            painter.drawPath(path)
            # Draw arrowheads at BOTH ends for the double-headed covariance arc
            for end_pt, toward in [(line.p1(), ctrl), (line.p2(), ctrl)]:
                dx = end_pt.x() - toward.x(); dy = end_pt.y() - toward.y()
                ang = np.arctan2(-dy, dx)
                off = 40 if (self.source.is_latent if end_pt == line.p1() else self.dest.is_latent) else 30
                tip = QPointF(end_pt.x() - off * np.cos(ang), end_pt.y() + off * np.sin(ang))
                a1 = tip + QPointF(np.sin(ang - np.pi/3)*self.arrowSize, np.cos(ang - np.pi/3)*self.arrowSize)
                a2 = tip + QPointF(np.sin(ang - np.pi + np.pi/3)*self.arrowSize, np.cos(ang - np.pi + np.pi/3)*self.arrowSize)
                painter.setBrush(pen_color)
                painter.drawPolygon(QPolygonF([tip, a1, a2]))
        else:
            # Straight directed arrow for measurement / structural paths
            painter.drawLine(line)
            angle = np.arctan2(-line.dy(), line.dx())
            dest_p = line.p2()
            offset = 45 if self.dest.is_latent else 35
            dest_p = QPointF(dest_p.x() - offset * np.cos(angle), dest_p.y() + offset * np.sin(angle))
            arrowP1 = dest_p + QPointF(np.sin(angle - np.pi/3)*self.arrowSize, np.cos(angle - np.pi/3)*self.arrowSize)
            arrowP2 = dest_p + QPointF(np.sin(angle - np.pi + np.pi/3)*self.arrowSize, np.cos(angle - np.pi + np.pi/3)*self.arrowSize)
            painter.setBrush(pen_color)
            painter.drawPolygon(QPolygonF([dest_p, arrowP1, arrowP2]))


class SEMCanvas(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.scene.setSceneRect(0, 0, 1000, 800)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.mode = "Select"   # "Select" | "Path" | "Covariance"
        self.temp_node = None
        self.nodes = []
        self.edges = []

    def mousePressEvent(self, event):
        pos = self.mapToScene(event.pos())
        item = self.scene.itemAt(pos, self.transform())
        
        if self.mode in ("Path", "Covariance"):
            node = None
            if isinstance(item, SEMNode):
                node = item
            elif item is not None:
                parent = item.parentItem()
                while parent:
                    if isinstance(parent, SEMNode):
                        node = parent
                        break
                    parent = parent.parentItem()

            if node:
                if not self.temp_node:
                    self.temp_node = node
                    self.scene.update()
                else:
                    if self.temp_node != node or self.mode == "Covariance":
                        # Covariance: allow self-loops (variance terms A ~~ A)
                        _is_cov = (self.mode == "Covariance")
                        edge = SEMEdge(self.temp_node, node, is_covariance=_is_cov)
                        self.scene.addItem(edge)
                        self.edges.append(edge)
                        edge.update_position()
                    self.temp_node = None
                    self.scene.update()
        else:
            super().mousePressEvent(event)

    def add_node(self, name, is_latent, pos=None):
        node = SEMNode(name, is_latent)
        if pos:
            node.setPos(pos)
        else:
            offset = (len(self.nodes) % 10) * 30
            node.setPos(150 + offset, 150 + offset)
        self.scene.addItem(node)
        self.nodes.append(node)
        return node

    def delete_selected(self):
        for item in self.scene.selectedItems():
            if isinstance(item, SEMNode):
                for edge in list(item.edges):
                    if edge in self.scene.items():
                        self.scene.removeItem(edge)
                        if edge in self.edges: self.edges.remove(edge)
                        if edge.source == item and edge in edge.dest.edges: edge.dest.edges.remove(edge)
                        elif edge.dest == item and edge in edge.source.edges: edge.source.edges.remove(edge)
                self.scene.removeItem(item)
                if item in self.nodes: self.nodes.remove(item)
            elif isinstance(item, SEMEdge):
                if item in item.source.edges: item.source.edges.remove(item)
                if item in item.dest.edges: item.dest.edges.remove(item)
                self.scene.removeItem(item)
                if item in self.edges: self.edges.remove(item)

    def generate_syntax(self):
        """Translate canvas edges into Lavaan/semopy syntax.

        Edge types:
          latent → observed   →  latent =~ observed   (measurement)
          any    → any        →  outcome ~ predictor  (structural)
          any   ↔↔ any        →  A ~~ B               (covariance / correlated error)
          self  ↔↔ self       →  A ~~ A               (explicit variance)

        Previously only measurement and structural lines were emitted; covariance
        edges drawn via the Covariance tool were silently ignored, causing the
        generated syntax to be wrong whenever the user tried to specify correlated
        errors or exogenous variable covariances.
        """
        measurement = {}
        structural  = {}
        covariances = []    # list of (A, B) tuples; A ~~ B

        for edge in self.edges:
            s = edge.source
            d = edge.dest
            if getattr(edge, 'is_covariance', False):
                # Both directions are equivalent in ~~ so always store canonical order
                pair = tuple(sorted([s.name, d.name])) if s.name != d.name else (s.name, d.name)
                if pair not in covariances:
                    covariances.append(pair)
            elif s.is_latent and not d.is_latent:
                if s.name not in measurement: measurement[s.name] = []
                measurement[s.name].append(d.name)
            else:
                if d.name not in structural: structural[d.name] = []
                structural[d.name].append(s.name)

        res = []
        if measurement:
            res.append("# Measurement Model")
            for k, v in measurement.items():
                res.append(f"{k} =~ " + " + ".join(v))
        if structural:
            if res: res.append("")
            res.append("# Structural Model")
            for k, v in structural.items():
                res.append(f"{k} ~ " + " + ".join(v))
        if covariances:
            if res: res.append("")
            res.append("# Covariances / Correlated Errors")
            for a, b in covariances:
                res.append(f"{a} ~~ {b}")

        return "\n".join(res)

    def load_example(self):
        self.scene.clear()
        self.nodes.clear()
        self.edges.clear()
        self.temp_node = None
        
        d = self.add_node("Depression", True, QPointF(250, 150))
        a = self.add_node("Anxiety", True, QPointF(550, 150))
        
        i1 = self.add_node("item1", False, QPointF(150, 350))
        i2 = self.add_node("item2", False, QPointF(350, 350))
        
        e1 = SEMEdge(d, i1); self.scene.addItem(e1); self.edges.append(e1)
        e2 = SEMEdge(d, i2); self.scene.addItem(e2); self.edges.append(e2)
        e3 = SEMEdge(d, a); self.scene.addItem(e3); self.edges.append(e3)
        
        for edge in [e1, e2, e3]: edge.update_position()
