import 'dart:convert';
import 'package:http/http.dart' as http;
import '../models/work_order.dart';

class ApiClient {
  static const baseUrl = 'https://fieldops-api.lumenfiber.example/v2';

  Future<List<WorkOrder>> todaysJobs(String techId) async {
    final r = await http.get(Uri.parse('$baseUrl/technicians/$techId/work-orders?date=today'));
    final list = jsonDecode(r.body) as List;
    return list.map((j) => WorkOrder.fromJson(j)).toList();
  }

  Future<Map<String, dynamic>> troubleshootingSteps(String faultCode) async {
    final r = await http.get(Uri.parse('$baseUrl/fault-codes/$faultCode/steps'));
    return jsonDecode(r.body);
  }

  Future<int> vanStock(String techId, String partNumber) async {
    final r = await http.get(Uri.parse('$baseUrl/technicians/$techId/van-stock/$partNumber'));
    return jsonDecode(r.body)['quantity'];
  }

  Future<void> closeJob(WorkOrder wo) async {
    await http.post(Uri.parse('$baseUrl/work-orders/${wo.id}/close'), body: jsonEncode(wo.toJson()),
        headers: {'Content-Type': 'application/json'});
  }
}
