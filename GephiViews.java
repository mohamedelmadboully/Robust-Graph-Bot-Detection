import java.awt.Color;
import java.io.*;
import java.nio.file.*;
import org.gephi.graph.api.*;
import org.gephi.project.api.ProjectController;
import org.gephi.preview.api.*;
import org.gephi.preview.types.EdgeColor;
import org.gephi.io.exporter.preview.PNGExporter;
import org.openide.util.Lookup;

/** Render the fixed Phase 4 node subset with Gephi Toolkit 0.10.1. */
public class GephiViews {
    static Path dir = Path.of("phase4_outputs");
    public static void main(String[] args) throws Exception {
        ProjectController project = Lookup.getDefault().lookup(ProjectController.class);
        project.newProject();
        GraphModel model = Lookup.getDefault().lookup(GraphController.class).getGraphModel();
        DirectedGraph graph = model.getDirectedGraph();
        var positions = Files.readAllLines(dir.resolve("layout_positions.csv"));
        for (String line : positions.subList(1,positions.size())) {
            String[] v = line.split(",");
            Node node = model.factory().newNode(v[0]);
            node.setX(Float.parseFloat(v[1])*1000);
            node.setY(Float.parseFloat(v[2])*1000);
            node.setSize(3.5f);
            node.setColor(new Color(0x00776F));
            graph.addNode(node);
        }
        PreviewController preview = Lookup.getDefault().lookup(PreviewController.class);
        PreviewProperties props = preview.getModel().getProperties();
        props.putValue(PreviewProperty.SHOW_NODE_LABELS,false);
        props.putValue(PreviewProperty.NODE_BORDER_WIDTH,0f);
        props.putValue(PreviewProperty.EDGE_CURVED,false);
        props.putValue(PreviewProperty.EDGE_COLOR,new EdgeColor(EdgeColor.Mode.ORIGINAL));
        props.putValue(PreviewProperty.EDGE_OPACITY,40f);
        props.putValue(PreviewProperty.EDGE_THICKNESS,0.65f);
        props.putValue(PreviewProperty.ARROW_SIZE,0f);
        props.putValue(PreviewProperty.BACKGROUND_COLOR,Color.WHITE);
        for (String tag : args) {
            graph.clearEdges();
            try (BufferedReader reader=Files.newBufferedReader(dir.resolve("gephi_edges_"+tag+".csv"))) {
                reader.readLine();
                String line;
                while ((line=reader.readLine())!=null) {
                    String[] v=line.split(",");
                    boolean added = line.endsWith(",added");
                    Edge edge=model.factory().newEdge(graph.getNode(v[0]),graph.getNode(v[1]),0,added?2:1,true);
                    edge.setColor(new Color(added?0xE55216:0x375974));
                    graph.addEdge(edge);
                }
            }
            preview.refreshPreview();
            PNGExporter png = new PNGExporter();
            png.setWorkspace(project.getCurrentWorkspace());
            png.setWidth(1800);
            png.setHeight(1800);
            png.setMargin(25);
            png.setTransparentBackground(false);
            try(OutputStream out=Files.newOutputStream(dir.resolve("view_"+tag+".png"))) {
                png.setOutputStream(out);
                if(!png.execute()) throw new IOException("Gephi export failed");
            }
            System.out.println(tag+" nodes "+graph.getNodeCount()+" edges "+graph.getEdgeCount());
        }
        System.exit(0);
    }
}
